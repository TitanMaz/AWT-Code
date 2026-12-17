# awt_agent.py -- AWT CODE agent: a tiny local coding agent.
#
# It puts an AGENT LOOP around the local Ollama model (qwen2.5-coder:3b):
#
#   1. You give it a coding task in plain English.
#   2. The model answers with ONE JSON action: a "thought" and a tool call.
#   3. MiniCode runs the tool (list/read/search files, write/edit a file,
#      or run a PowerShell command) and sends the result back as an observation.
#   4. The model looks at the result, decides the next step, and repeats
#      until it calls "finish" (or runs out of steps).
#
# The model is constrained to valid JSON (Ollama structured output), so even a
# small 3B model can drive the loop. Edits and commands ask your permission
# unless you pass --yes.
#
# Usage:
#   # from inside any project folder (uses the ai-journey virtual env):
#   C:\Users\super\ai-journey\.venv\Scripts\python.exe C:\Users\super\ai-journey\awt_agent.py
#
#   # or from ai-journey, pointing at another folder:
#   .\.venv\Scripts\python.exe awt_agent.py --dir C:\path\to\project
#
#   # one-shot task, auto-approve edits and commands (careful!):
#   .\.venv\Scripts\python.exe awt_agent.py --dir agent_tests\demo_project --yes -p "Find and fix the bug in math_utils.py, then run the tests."
#
# Tools the agent can use:
#   list_files, read_file, search_files, write_file, edit_file, run_command, finish
#
# Needs: Ollama running with qwen2.5-coder:3b (or --model to pick another).

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from awt_chat import DEFAULT_HOST, DEFAULT_MODEL, ollama_error_text

HERE = Path(__file__).resolve().parent
IGNORE_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "__pycache__", "node_modules",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode", ".next",
    ".cache", "dist", "build", "site-packages", "agent_tests",
}
MAX_OBS_CHARS = 6000
MAX_READ_LINES = 250
MAX_LIST_ENTRIES = 220
MAX_SEARCH_MATCHES = 60
MAX_FILE_BYTES = 800_000

TOOLS = ["list_files", "read_file", "search_files", "write_file", "append_file", "edit_file", "run_command", "finish"]

TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string", "description": "One short sentence: why this step."},
        "tool": {"type": "string", "enum": TOOLS, "description": "The tool to call next."},
        "args": {
            "type": "object",
            "description": (
                "Arguments for the tool. list_files: {path}. read_file: {path}. "
                "search_files: {pattern, path?}. write_file: {path, content}. "
                "append_file: {path, content} adds text to the end of a file. "
                "edit_file: {path, old, new} where old is EXACT existing text copied from "
                "read_file (remove only the 'N: ' line-number prefixes; KEEP all line breaks, "
                "blank lines and spaces) and new is the replacement text. "
                "run_command: {command}. finish: {summary}."
            ),
        },
    },
    "required": ["thought", "tool", "args"],
}


class ToolError(Exception):
    """A mistake the agent can recover from (bad path, text not found, ...)."""


def truncate(text, limit=MAX_OBS_CHARS):
    text = str(text)
    if len(text) <= limit:
        return text
    head = text[: int(limit * 0.75)]
    tail = text[-int(limit * 0.2):]
    return head + f"\n... [truncated {len(text) - len(head) - len(tail)} chars] ...\n" + tail


class MiniCodeAgent:
    def __init__(self, root, model=DEFAULT_MODEL, host=DEFAULT_HOST, auto_approve=False,
                 max_steps=12, temperature=0.2, num_ctx=4096, verbose=False,
                 on_event=None, approver=None, should_stop=None, quiet=False):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise SystemExit(f"Workspace folder does not exist: {self.root}")
        self.model = model
        self.host = host.rstrip("/")
        self.auto_approve = auto_approve
        self.max_steps = max_steps
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.verbose = verbose
        self.on_event = on_event      # callback(dict) for the web UI / logs
        self.approver = approver      # callback(action, detail) -> bool (replaces terminal prompt)
        self.should_stop = should_stop  # callback() -> bool, checked between steps
        self.quiet = quiet            # True = do not print to the terminal
        self.files_read = set()
        self.allow_test_edits = False

    def emit(self, event_type, **data):
        if self.on_event is None:
            return
        try:
            self.on_event({"type": event_type, **data})
        except Exception:
            pass

    def log(self, *args, **kwargs):
        if not self.quiet:
            print(*args, **kwargs)

    @staticmethod
    def is_test_file(path):
        name = Path(path).name.lower()
        return name.startswith("test_") or name.endswith("_test.py") or name == "tests.py"

    def guard_test_file(self, path):
        if self.is_test_file(path) and not self.allow_test_edits:
            raise ToolError(
                f"{path} is a test file and tests are protected: do NOT change tests to make them "
                "pass. Find and fix the bug in the source code instead. "
                "(If the user really wants to change a test, they can run with --edit-tests.)"
            )

    # ------------------------------------------------------------ prompts
    def workspace_overview(self):
        entries = []
        try:
            for p in sorted(self.root.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
                if p.name in IGNORE_DIRS or p.name.startswith("."):
                    continue
                entries.append(p.name + ("/" if p.is_dir() else ""))
                if len(entries) >= 40:
                    entries.append("...")
                    break
        except Exception:
            pass
        return ", ".join(entries) if entries else "(empty folder)"

    def system_prompt(self):
        return (
            "You are MiniCode, a careful coding agent working inside a project folder on the user's laptop.\n"
            f"Workspace root: {self.root}\n"
            f"Top-level files: {self.workspace_overview()}\n"
            "System: Windows. Shell for run_command: PowerShell. The command `python` uses the right Python environment.\n\n"
            "Reply with EXACTLY ONE JSON object and nothing else, using this shape:\n"
            '{"thought": "brief reason for this step", "tool": "<tool name>", "args": {...}}\n'
            "Never use markdown fences. Always include thought, tool and args.\n\n"
            "Tools:\n"
            '- list_files: {"path": "."}  list files and folders (optional path, default ".")\n'
            '- read_file: {"path": "file.py"}  read a text file with line numbers\n'
            '- search_files: {"pattern": "text or regex", "path": "."}  search inside files\n'
            '- write_file: {"path": "file.py", "content": "full new file text"}  create a new file or overwrite a whole file\n'
            '- append_file: {"path": "file.py", "content": "\\n\\ndef subtract(a, b):\\n    return a - b\\n"}  add text to the END of an existing file. To ADD a new function/class to an existing file, use append_file (do not use edit_file with placeholder text like "No changes").\n'
            '- edit_file: {"path": "file.py", "old": "exact existing text", "new": "replacement"}  replace one exact unique piece of text. '
            'You MUST read the file with read_file first. Copy old verbatim from the read_file output (drop only the "N: " line-number prefixes). '
            'Keep the real line breaks as \\n in the JSON string and keep indentation. Never squash several lines into one line. '
            'Both "old" and "new" are required strings.\n'
            '- run_command: {"command": "python test.py"}  run a PowerShell command in the workspace root and see output (optional "timeout" seconds)\n'
            '- finish: {"summary": "what you found or changed"}  call this when the task is complete\n\n'
            "Rules:\n"
            "1. Explore first: list files and read the relevant files before editing. Never guess file contents.\n"
            "2. Make the smallest change that solves the task. Use edit_file for small changes, write_file for new files, and append_file to add new code to the end of an existing file.\n"
            "3. Fix SOURCE code, never tests. Test files (test_*.py) are read-only/protected: never try to edit them or change expected values; if a test fails, the bug is in the code being tested.\n"
            "4. If the task mentions tests, run them with run_command first to see the real failure, then read the file the task says has the bug.\n"
            "5. After changing code, verify it: run the tests or the program with run_command.\n"
            "6. If a tool returns an error, read it carefully and try a different approach. Never repeat an edit that failed; re-read the file and copy the exact lines instead.\n"
            "7. Use relative paths inside the workspace. Never try to access files outside it.\n"
            "8. When the task is done (and verified), call finish with a short summary of what you did."
        )

    # ------------------------------------------------------------ helpers
    def rel(self, path):
        try:
            return str(path.relative_to(self.root)).replace("\\", "/")
        except ValueError:
            return str(path)

    def resolve(self, path):
        if path is None or str(path).strip() == "":
            path = "."
        p = Path(str(path))
        if not p.is_absolute():
            p = self.root / p
        resolved = p.resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError:
            raise ToolError(
                f"Path '{path}' is outside the workspace. Use paths relative to the workspace root."
            )
        return resolved

    def approve(self, action, detail):
        if self.auto_approve:
            if self.should_stop is not None and self.should_stop():
                return False
            self.emit("permission", action=action, detail=str(detail), allowed=True, auto=True)
            return True
        if self.approver is not None:
            allowed = bool(self.approver(action, str(detail)))
            self.emit("permission", action=action, detail=str(detail), allowed=allowed, auto=False)
            return allowed
        self.log(f"\n  Permission needed to {action}:")
        for line in str(detail).splitlines()[:20] or [""]:
            self.log(f"    {line}")
        try:
            answer = input("  Allow? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            answer = ""
        allowed = answer in {"y", "yes"}
        self.emit("permission", action=action, detail=str(detail), allowed=allowed, auto=False)
        return allowed

    def _walk_files(self, base, max_files=4000):
        count = 0
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.startswith("."))
            for name in sorted(filenames):
                if name.startswith("."):
                    continue
                yield Path(dirpath) / name
                count += 1
                if count >= max_files:
                    return

    # ------------------------------------------------------------ tools
    def tool_list_files(self, args):
        base = self.resolve(args.get("path", "."))
        if not base.exists():
            raise ToolError(f"Path does not exist: {args.get('path', '.')}")
        if base.is_file():
            return self.rel(base)
        lines = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.startswith("."))
            here = Path(dirpath)
            depth = len(here.relative_to(base).parts)
            if depth >= 4:
                dirnames[:] = []
            for d in dirnames:
                lines.append(self.rel(here / d) + "/")
            for f in sorted(filenames):
                if f.startswith("."):
                    continue
                lines.append(self.rel(here / f))
            if len(lines) >= MAX_LIST_ENTRIES:
                lines = lines[:MAX_LIST_ENTRIES]
                lines.append("... (list truncated; use list_files with a subfolder)")
                break
        return "\n".join(lines) if lines else "(folder is empty)"

    def tool_read_file(self, args):
        target = self.resolve(args.get("path"))
        if not target.exists():
            raise ToolError(f"File does not exist: {args.get('path')}")
        if target.is_dir():
            raise ToolError(f"'{args.get('path')}' is a folder, not a file. Use list_files.")
        if target.stat().st_size > MAX_FILE_BYTES:
            raise ToolError(f"File is too big to read ({target.stat().st_size} bytes).")
        raw = target.read_bytes()
        if b"\x00" in raw[:2048]:
            raise ToolError(f"'{args.get('path')}' looks like a binary file, not text.")
        self.files_read.add(target)
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)
        start = 1
        end = total
        try:
            if args.get("start") is not None:
                start = max(1, int(args["start"]))
            if args.get("end") is not None:
                end = min(total, int(args["end"]))
        except (TypeError, ValueError):
            raise ToolError("start and end must be line numbers.")
        if end < start:
            raise ToolError("end line must be >= start line.")
        shown = lines[start - 1:end]
        clipped = shown[:MAX_READ_LINES]
        out = [f"{start + i}: {line}" for i, line in enumerate(clipped)]
        if len(clipped) < len(shown) or (start > 1 or end < total):
            out.append(
                f"... (showing lines {start}-{start + len(clipped) - 1} of {total}; "
                f"use start/end to read more)"
            )
        elif clipped and clipped[0].strip() == "" and len(lines) == 1:
            return "(empty file)"
        if not out:
            return "(empty file)"
        out.append(
            "(To change lines with edit_file: copy the exact text WITHOUT the 'N: ' prefix, "
            "keeping line breaks and spacing; or use start/end line numbers.)"
        )
        return "\n".join(out)

    def tool_search_files(self, args):
        pattern = args.get("pattern")
        if not pattern:
            raise ToolError("search_files needs a 'pattern' string.")
        try:
            regex = re.compile(str(pattern), re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(str(pattern)), re.IGNORECASE)
        base = self.resolve(args.get("path", "."))
        if base.is_file():
            files = [base]
        else:
            files = self._walk_files(base)
        matches = []
        files_scanned = 0
        for path in files:
            files_scanned += 1
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
                raw = path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:1024]:
                continue
            text = raw.decode("utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    matches.append(f"{self.rel(path)}:{lineno}: {line.strip()[:200]}")
                    if len(matches) >= MAX_SEARCH_MATCHES:
                        break
            if len(matches) >= MAX_SEARCH_MATCHES:
                break
        if not matches:
            return f"No matches for {pattern!r}."
        extra = f"\n... (stopped at {MAX_SEARCH_MATCHES} matches)" if len(matches) >= MAX_SEARCH_MATCHES else ""
        return "\n".join(matches) + extra

    def tool_write_file(self, args):
        target = self.resolve(args.get("path"))
        content = args.get("content")
        if content is None:
            raise ToolError("write_file needs 'path' and 'content'.")
        if not isinstance(content, str):
            content = str(content)
        if target.is_dir():
            raise ToolError(f"'{args.get('path')}' is a folder, not a file.")
        existed = target.exists()
        if existed:
            self.guard_test_file(args.get("path", ""))
        if existed and target not in self.files_read:
            raise ToolError(
                f"Read {args.get('path')} with read_file before overwriting it, or use edit_file for a small change."
            )
        old = target.read_text(encoding="utf-8", errors="replace") if existed else ""
        if not self.approve(
            f"{'overwrite' if existed else 'create'} file {self.rel(target)}",
            f"({len(content)} characters, {content.count(chr(10)) + 1} lines)\n"
            + "\n".join(content.splitlines()[:12]) + ("\n..." if content.count("\n") > 12 else ""),
        ):
            raise ToolError("The user denied permission to write this file.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        verb = "Updated" if existed else "Created"
        return f"{verb} {self.rel(target)} ({len(content)} chars, {content.count(chr(10)) + 1} lines)."

    @staticmethod
    def _norm_loose(line):
        """Normalize a line for forgiving matching: ignore spacing and quote style."""
        s = line.strip()
        s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        s = s.replace("`", "'").replace('"', "'")
        s = re.sub(r"\s+", " ", s)
        return s

    def _fuzzy_span(self, lines, old):
        """Find the unique line range (1-based lo, hi) that old roughly describes."""
        old_parts = [(i, self._norm_loose(ln)) for i, ln in enumerate(old.split("\n")) if ln.strip()]
        if not old_parts:
            return None
        file_norm = [self._norm_loose(ln) for ln in lines]
        if len(old_parts) == 1:
            target = old_parts[0][1]
            hits = [i for i, ln in enumerate(file_norm) if ln == target]
            if len(hits) == 1 and lines[hits[0]].strip():
                return hits[0] + 1, hits[0] + 1
            return None
        first, last = old_parts[0][1], old_parts[-1][1]
        starts = [i for i, ln in enumerate(file_norm) if ln == first]
        ends = [i for i, ln in enumerate(file_norm) if ln == last]
        pairs = [(i, j) for i in starts for j in ends if j > i and (j - i) <= len(old_parts) * 3 + 4]
        if len(pairs) == 1:
            i, j = pairs[0]
            return i + 1, j + 1
        # Fallback: first line unique, last line appears after it -> nearest one.
        if len(starts) == 1 and len(ends) >= 1:
            after = [j for j in ends if j > starts[0]]
            if after:
                return starts[0] + 1, after[0] + 1
        if len(ends) == 1 and len(starts) >= 1:
            before = [i for i in starts if i < ends[0]]
            if before:
                return before[-1] + 1, ends[0] + 1
        return None

    @staticmethod
    def _strip_line_numbers(block):
        """Drop leading '12: ' prefixes if the model copied numbered lines."""
        lines = block.splitlines()
        pattern = re.compile(r"^\s*(\d+): ?(.*)$")
        matched = [pattern.match(line) for line in lines]
        numbered = sum(1 for m in matched if m) >= max(1, (len(lines) + 1) // 2)
        if numbered:
            return "\n".join(m.group(2) if m else line for line, m in zip(lines, matched))
        return block

    def tool_append_file(self, args):
        target = self.resolve(args.get("path"))
        if not args.get("path") or str(args.get("path")).strip() in ("", "."):
            raise ToolError("append_file needs a 'path' to a file.")
        content = args.get("content")
        if content is None:
            raise ToolError("append_file needs 'path' and 'content' (the text to add at the end).")
        content = str(content)
        if target.is_dir():
            raise ToolError(f"'{args.get('path')}' is a folder, not a file.")
        existed = target.exists()
        if existed:
            self.guard_test_file(args.get("path", ""))
        if not self.approve(
            f"append to file {self.rel(target)}" if existed else f"create file {self.rel(target)}",
            f"({len(content)} characters to add at the end)\n"
            + "\n".join(content.splitlines()[:15]) + ("\n..." if content.count("\n") > 15 else ""),
        ):
            raise ToolError("The user denied permission to add this text.")
        target.parent.mkdir(parents=True, exist_ok=True)
        prefix = ""
        if existed:
            try:
                old = target.read_text(encoding="utf-8", errors="replace")
            except OSError:
                old = ""
            if old and not old.endswith("\n"):
                prefix = "\n"
        with open(target, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(prefix + content + ("" if content.endswith("\n") else "\n"))
        verb = "Appended to" if existed else "Created"
        return f"{verb} {self.rel(target)} ({len(content)} chars added)."

    def tool_edit_file(self, args):
        target = self.resolve(args.get("path"))
        self.guard_test_file(args.get("path", ""))
        if not target.exists() or target.is_dir():
            raise ToolError(f"File does not exist: {args.get('path')}")
        if target not in self.files_read:
            raise ToolError(
                f"You must call read_file on {args.get('path')} first so you can copy the exact "
                "existing text. Do not guess file contents."
            )
        new = args.get("new")
        if new is None:
            raise ToolError(
                "edit_file is missing the required 'new' field (the replacement text). "
                'Use {"path": "file.py", "old": "exact existing text", "new": "replacement text"}.'
            )
        new = str(new)
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        old = args.get("old")

        # Line-number form: {"path", "start", "end", "new"}
        if old is None and args.get("start") is not None:
            try:
                start = max(1, int(args["start"]))
                end = int(args.get("end", start))
            except (TypeError, ValueError):
                raise ToolError("start and end must be line numbers.")
            if end < start or start > len(lines):
                raise ToolError(f"Invalid line range {start}-{end}; the file has {len(lines)} lines.")
            end = min(end, len(lines))
            old = "\n".join(lines[start - 1:end])
            replacement_lines = new.splitlines()
            if not self.approve(
                f"edit file {self.rel(target)} lines {start}-{end}",
                "REMOVE:\n" + "\n".join(lines[start - 1:end][:10])
                + "\nADD:\n" + "\n".join(replacement_lines[:10]),
            ):
                raise ToolError("The user denied permission to edit this file.")
            updated_lines = lines[:start - 1] + replacement_lines + lines[end:]
            trailing_nl = "\n" if text.endswith("\n") or not text else ""
            target.write_text("\n".join(updated_lines) + trailing_nl, encoding="utf-8")
            return f"Edited {self.rel(target)} at lines {start}-{end} (replaced 1 block)."

        if old is None:
            raise ToolError("edit_file needs 'old' text or 'start' and 'end' line numbers.")
        old = self._strip_line_numbers(str(old).replace("\r\n", "\n"))
        new = new.replace("\r\n", "\n")
        text = text.replace("\r\n", "\n")
        if old == "":
            raise ToolError("'old' text must not be empty. Use write_file to create a new file.")
        if old == new:
            raise ToolError("'old' and 'new' are identical; nothing to change.")
        if not target.exists() or target.is_dir():
            raise ToolError(f"File does not exist: {args.get('path')}")

        old = old.strip("\n")
        count = text.count(old)
        if count == 0:
            # Forgiving retry: ignore trailing spaces on each line.
            trimmed_old = "\n".join(line.rstrip() for line in old.split("\n"))
            trimmed_text = "\n".join(line.rstrip() for line in text.split("\n"))
            if trimmed_old and trimmed_text.count(trimmed_old) == 1:
                old = trimmed_old
                text = trimmed_text
                count = 1
        if count == 0:
            # Forgiving retry 2: match the first and last real lines, ignoring
            # indentation / quote style / skipped middle lines. Small models often
            # paraphrase quote marks or drop docstring lines when copying.
            span = self._fuzzy_span(lines, old)
            if span is not None:
                lo, hi = span
                anchor_indent = re.match(r"\s*", lines[lo - 1]).group(0)
                new_lines = new.split("\n")
                if anchor_indent and new_lines and not new_lines[0].startswith(anchor_indent):
                    new_lines = [
                        (anchor_indent + ln) if ln.strip() else ln for ln in new_lines
                    ]
                if not self.approve(
                    f"edit file {self.rel(target)} lines {lo}-{hi} (fuzzy match)",
                    "REMOVE:\n" + "\n".join(lines[lo - 1:hi][:10])
                    + "\nADD:\n" + "\n".join(new_lines[:10]),
                ):
                    raise ToolError("The user denied permission to edit this file.")
                updated_lines = lines[:lo - 1] + new_lines + lines[hi:]
                trailing_nl = "\n" if text.endswith("\n") or not text else ""
                target.write_text("\n".join(updated_lines) + trailing_nl, encoding="utf-8")
                return (
                    f"Edited {self.rel(target)} at lines {lo}-{hi} "
                    "(replaced 1 block; matched approximately, please verify by re-reading or running tests)."
                )
        if count == 0:
            # Show the closest real lines so the model can copy them exactly.
            first_word = ""
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", old):
                first_word = token
                break
            hint_lines = []
            if first_word:
                for i, line in enumerate(lines, 1):
                    if first_word in line:
                        hint_lines.append(i)
            hint = ""
            if hint_lines:
                lo = max(1, hint_lines[0] - 1)
                hi = min(len(lines), hint_lines[0] + max(6, len(old.splitlines()) + 2))
                hint = (
                    "\nHere are the real lines (copy them EXACTLY, keep line breaks and "
                    "spaces, drop the 'N: ' prefixes):\n"
                    + "\n".join(f"{i}: {lines[i - 1]}" for i in range(lo, hi + 1))
                )
            raise ToolError(
                f"Could not find the exact 'old' text in {self.rel(target)}. "
                "Your 'old' text must match the file character-for-character, including "
                "line breaks and indentation (do not squash lines together)." + hint
            )
        if count > 1:
            raise ToolError(
                f"The 'old' text appears {count} times in {self.rel(target)}. "
                "Include more surrounding lines so it is unique."
            )
        if not self.approve(
            f"edit file {self.rel(target)}",
            "REMOVE:\n" + "\n".join(old.splitlines()[:10]) + "\nADD:\n" + "\n".join(new.splitlines()[:10]),
        ):
            raise ToolError("The user denied permission to edit this file.")
        updated = text.replace(old, new, 1)
        target.write_text(updated, encoding="utf-8")
        line_no = text[:text.index(old)].count("\n") + 1
        return f"Edited {self.rel(target)} at line {line_no} (replaced 1 occurrence)."

    def tool_run_command(self, args):
        command = args.get("command")
        if not command:
            raise ToolError("run_command needs a 'command' string.")
        command = str(command)
        try:
            timeout = max(1, min(300, int(args.get("timeout", 60))))
        except (TypeError, ValueError):
            timeout = 60
        if not self.approve("run command", command):
            raise ToolError("The user denied permission to run this command.")
        env = os.environ.copy()
        python_dir = str(Path(sys.executable).resolve().parent)
        env["PATH"] = python_dir + os.pathsep + env.get("PATH", "")
        env["PYTHONUTF8"] = "1"
        try:
            if os.name == "nt":
                cmd = ["powershell", "-NoProfile", "-Command", command]
            else:
                cmd = ["bash", "-lc", command]
            proc = subprocess.run(
                cmd, cwd=str(self.root), env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"Command timed out after {timeout} seconds: {command}")
        except Exception as exc:
            raise ToolError(f"Could not run command: {exc}")
        parts = [f"exit code: {proc.returncode}"]
        if proc.stdout.strip():
            parts.append("stdout:\n" + proc.stdout.rstrip())
        if proc.stderr.strip():
            parts.append("stderr:\n" + proc.stderr.rstrip())
        if len(parts) == 1:
            parts.append("(no output)")
        return truncate("\n".join(parts))

    def execute_tool(self, tool, args):
        handlers = {
            "list_files": self.tool_list_files,
            "read_file": self.tool_read_file,
            "search_files": self.tool_search_files,
            "write_file": self.tool_write_file,
            "append_file": self.tool_append_file,
            "edit_file": self.tool_edit_file,
            "run_command": self.tool_run_command,
        }
        handler = handlers.get(tool)
        if handler is None:
            raise ToolError(f"Unknown tool '{tool}'. Available tools: {', '.join(TOOLS)}.")
        return truncate(handler(args))

    # ------------------------------------------------------------ model
    def ask_model(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": TOOL_SCHEMA,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": 800,
            },
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            msg = ollama_error_text(exc, self.host, self.model)
            self.log("\n! " + msg)
            self.emit("error", message=msg)
            return None
        if "error" in result:
            msg = f"Ollama error: {result['error']}"
            self.log(f"\n! {msg}")
            self.emit("error", message=msg)
            return None
        return result.get("message", {}).get("content", "")

    @staticmethod
    def parse_action(content):
        """Turn the model's reply into (thought, tool, args), or None."""
        if not content:
            return None
        text = content.strip()
        obj = None
        try:
            obj = json.loads(text)
        except Exception:
            decoder = json.JSONDecoder()
            for i, ch in enumerate(text):
                if ch == "{":
                    try:
                        obj, _ = decoder.raw_decode(text[i:])
                        break
                    except Exception:
                        continue
        if not isinstance(obj, dict):
            return None
        tool = obj.get("tool") or obj.get("name") or obj.get("action") or obj.get("tool_name")
        if tool is None and ("final" in obj or "summary" in obj):
            tool = "finish"
            obj.setdefault("args", {"summary": obj.get("final") or obj.get("summary")})
        thought = str(obj.get("thought") or obj.get("reasoning") or "").strip()
        args = obj.get("args", obj.get("arguments", obj.get("parameters", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        if not tool:
            return None
        return thought, str(tool).strip(), args

    def prune_history(self, messages):
        """Keep old tool outputs from filling up the small context window."""
        budget = max(5000, int(self.num_ctx * 2.7))
        total = sum(len(m.get("content", "")) for m in messages)
        if total <= budget:
            return messages
        # Trim the largest old observation messages first (keep the newest 3 intact).
        obs_indices = [
            i for i, m in enumerate(messages)
            if m.get("role") == "user" and str(m.get("content", "")).startswith("Observation from ")
        ]
        for i in obs_indices[:-3]:
            if total <= budget:
                break
            content = messages[i]["content"]
            if len(content) > 700:
                new_content = content[:500] + "\n... [older observation trimmed to save context]"
                total -= len(content) - len(new_content)
                messages[i]["content"] = new_content
        return messages

    # ------------------------------------------------------------ loop
    def run_task(self, task):
        self.log(f"\nTask: {task}")
        self.emit("run_start", task=task)
        self.files_read = set()
        messages = [
            {"role": "system", "content": self.system_prompt()},
            {"role": "user", "content": f"Task: {task}"},
        ]
        last_failed_sig = None
        last_failed_error = ""
        repeat_count = 0
        failed_calls = {}
        for step in range(1, self.max_steps + 1):
            if self.should_stop is not None and self.should_stop():
                self.emit("stopped", message="Stopped by you.")
                self.log("\n! Stopped by user.")
                return None
            self.emit("thinking", step=step)
            self.prune_history(messages)
            content = self.ask_model(messages)
            if content is None:
                return None
            if self.should_stop is not None and self.should_stop():
                self.emit("stopped", message="Stopped by you.")
                self.log("\n! Stopped by user.")
                return None
            action = self.parse_action(content)
            if action is None:
                self.log(f"[step {step}] (invalid reply, asking model to correct it)")
                self.emit("step", step=step, thought="", tool="(invalid reply)", args={},
                          note="Reply was not valid JSON - asking the model to try again.")
                messages.append({"role": "assistant", "content": content or ""})
                messages.append({
                    "role": "user",
                    "content": 'Your reply was not valid JSON. Reply with ONE valid JSON object with keys "thought", "tool" and "args".',
                })
                continue

            thought, tool, args = action
            if thought:
                self.log(f"\n[step {step}] {thought}")
            if tool == "finish":
                summary = str(args.get("summary") or args.get("answer") or args.get("message") or thought or "Done.")
                self.log(f"\nMiniCode: {summary}\n")
                self.emit("finish", step=step, thought=thought, summary=summary)
                return summary

            self.emit("step", step=step, thought=thought, tool=tool, args=args)
            brief = json.dumps(args, ensure_ascii=False)
            if len(brief) > 260:
                brief = brief[:257] + "..."
            self.log(f"  -> {tool} {brief}")
            sig = (tool, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if sig == last_failed_sig or failed_calls.get(sig):
                repeat_count += 1
                observation = (
                    f"Error: you already tried this exact call and it failed: {last_failed_error}\n"
                    f"You have now tried it {failed_calls.get(sig, 1) + 1} times. STOP repeating it. "
                    "Take a DIFFERENT next step: call read_file on the file, change the arguments, "
                    "or call finish."
                )
                failed_calls[sig] = failed_calls.get(sig, 1) + 1
            else:
                repeat_count = 0
                try:
                    observation = self.execute_tool(tool, args)
                    last_failed_sig = None
                    last_failed_error = ""
                except ToolError as exc:
                    observation = f"Error: {exc}"
                    last_failed_sig = sig
                    last_failed_error = str(exc)
                    failed_calls[sig] = 1
                except Exception as exc:  # never let a tool crash the whole agent
                    observation = f"Error: unexpected tool failure: {exc}"
                    last_failed_sig = sig
                    last_failed_error = str(exc)
                    failed_calls[sig] = 1

            self.emit("observation", step=step, tool=tool, text=observation,
                      error=observation.startswith("Error:"))
            preview = observation if len(observation) <= 500 else observation[:500] + "\n... [truncated preview]"
            for line in preview.splitlines()[:8]:
                self.log(f"     {line}")
            if len(preview.splitlines()) > 8:
                self.log("     ...")
            if self.verbose:
                self.log("     --- full observation ---")
                self.log(observation)

            messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": (
                    f"Observation from {tool}:\n{observation}\n\n"
                    "Decide the next step. Reply with ONE JSON object; call finish when the task is complete."
                ),
            })

        message = f"Stopped after {self.max_steps} steps without finishing. Try a smaller task or raise max steps."
        self.log(f"\n! {message}\n")
        self.emit("max_steps", message=message)
        return None


def check_model(host, model):
    try:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(ollama_error_text(exc, host, model))
        return False
    names = [m.get("name", "") for m in data.get("models", [])]
    if model not in names and model + ":latest" not in names:
        print(f"Model '{model}' is not installed in Ollama. Installed: {', '.join(names) or '(none)'}")
        print(f"Run: ollama pull {model}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(
        description="MiniCode: a tiny local coding agent (like a mini Claude Code / OpenCode) using Ollama."
    )
    parser.add_argument("-p", "--prompt", help="one-shot task; if omitted, start interactive mode")
    parser.add_argument("--dir", default=".", help="workspace/project folder the agent may work in (default: current folder)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default: {DEFAULT_MODEL})")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Ollama URL (default: {DEFAULT_HOST})")
    parser.add_argument("--yes", action="store_true", help="auto-approve file edits and commands (use with care)")
    parser.add_argument("--max-steps", type=int, default=12, help="max agent steps per task (default 12)")
    parser.add_argument("--temperature", type=float, default=0.2, help="model randomness (default 0.2; lower = steadier)")
    parser.add_argument("--num-ctx", type=int, default=4096, help="context size in tokens (default 4096)")
    parser.add_argument("--verbose", action="store_true", help="print full tool observations")
    parser.add_argument("--edit-tests", action="store_true", help="allow the agent to edit test_*.py files (protected by default)")
    args = parser.parse_args()

    host = args.host.rstrip("/")
    root = Path(args.dir).resolve()
    print("MiniCode -- a tiny local coding agent (like a mini Claude Code / OpenCode)")
    print(f"Workspace: {root}")
    print(f"Model: {args.model} | steps/task: {args.max_steps} | auto-approve edits & commands: {'YES' if args.yes else 'no (you will be asked)'}")
    if not check_model(host, args.model):
        sys.exit(1)

    agent = MiniCodeAgent(
        root=root, model=args.model, host=host, auto_approve=args.yes,
        max_steps=args.max_steps, temperature=args.temperature,
        num_ctx=args.num_ctx, verbose=args.verbose,
    )
    agent.allow_test_edits = args.edit_tests

    if args.prompt:
        agent.run_task(args.prompt)
        return

    print("Type a coding task in plain English (or 'quit' to exit).")
    print("Examples: 'What does this project do?'  'Fix the failing test.'  'Add a function that reverses a string.'\n")
    while True:
        try:
            task = input("Task: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not task:
            continue
        if task.lower() in {"quit", "exit", "/quit", "/exit"}:
            print("Bye!")
            break
        agent.run_task(task)


if __name__ == "__main__":
    main()
