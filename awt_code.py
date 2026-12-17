# awt_code.py -- AWT CODE: a chat + coding agent in the terminal.
#
# One window, no browser, no web server: a calm transcript, a prompt box and
# clean permission prompts, drawn with ANSI escape codes (standard library
# only). Two tools in one:
#
#   code mode  -- the AWT CODE agent (awt_agent.py): reads files, edits
#                 code and runs commands in your project folder, asking first.
#   chat mode  -- a plain streaming assistant powered by the same local Ollama
#                 model. Ask anything; Tab switches between the two.
#
# Run:
#   .\.venv\Scripts\python.exe awt_code.py --dir agent_tests\demo_project
#   .\.venv\Scripts\python.exe awt_code.py --dir C:\path\to\project --mode chat
#
# Keys:
#   Enter send · Ctrl+J new line · Tab chat/code mode · Esc or Ctrl+X stop
#   Ctrl+T auto-accept · Ctrl+O expand tool results · PgUp/PgDn scroll
#   Ctrl+N new conversation · Ctrl+C stop/clear (again to quit) · Ctrl+Q quit
#   Permission prompt: arrows + Enter, or Y yes · A yes to all · N no
#
# Needs: Windows Terminal / modern PowerShell (Linux/macOS works best-effort),
# Ollama running with qwen2.5-coder:3b, and awt_agent.py + awt_chat.py nearby.
# (awt_agent.py is still there for plain scrolling output and scripts.)

import argparse
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

from awt_agent import DEFAULT_HOST, DEFAULT_MODEL, IGNORE_DIRS, MiniCodeAgent
from awt_chat import ollama_error_text

# ---------------------------------------------------------------- look & feel
BG = "#161614"          # warm near-black, quiet on the eyes
PANEL = "#1f1e1b"       # raised surface for the permission box
RULE = "#3b3833"        # thin horizontal rules around the prompt
BOX_LINE = "#4c463e"    # permission box border
TEXT = "#ece9e2"        # primary text
MUTED = "#b8b2a6"       # thoughts, info text, tool arguments
OBS = "#9a948a"         # tool result previews
DIM = "#837d73"         # metadata, hints
FAINT = "#615c54"       # placeholders, "more lines" hints
ACCENT = "#6ea8fe"      # blue accent: prompt, spinner, bullets, mode
GREEN = "#8fb47c"
GREEN_SOFT = "#a8c59a"
RED = "#e06c65"
RED_SOFT = "#d9928c"
AMBER = "#d9a05b"
CODE_INLINE = "#9ec5fb"  # light blue for `inline code` in replies

SPINNER_FRAMES = ["\u280b", "\u2819", "\u2839", "\u2838", "\u283c", "\u2834", "\u2826", "\u2827", "\u2807", "\u280f"]
LOGO_LINES = [
    "  ▄▀█  █   █  ▀█▀    ▄▀▀  ▄▀▄  █▀▄  █▀▀  ",
    "  █▀█  █ █ █   █     █    █ █  █ █  █▀▀  ",
    "  ▀ ▀  ▀ ▀ ▀   ▀     ▀▀▀  ▀▀▀  ▀▀   ▀▀▀  ",
]

SPINNER_FRAME_SECS = 0.12
MIN_W, MIN_H = 64, 18
MAX_COMPOSER_LINES = 6
OBS_PREVIEW_LINES = 3
OBS_EXPANDED_LINES = 40
WRITE_TOOLS = ("write_file", "append_file", "edit_file")
CHAT_PAIRS_KEPT = 6      # how many past user/assistant exchanges chat remembers
CHAT_HISTORY_CHARS = 9000

HELP_TEXT = """Commands
  /help              show this help
  /clear             start a new conversation
  /chat [message]    switch to chat mode (and send it)
  /code [task]       switch to code mode (and start it)
  /mode [chat|code]  show or change the mode
  /auto [on|off]     toggle auto-accept
  /files             list files in the workspace
  /status            show workspace, model, connection
  /quit              exit AWT CODE

Keys
  Enter / Ctrl+J     send / new line
  Tab                switch between chat and code mode
  Esc or Ctrl+X      stop the current reply or task
  Ctrl+T             toggle auto-accept
  Ctrl+O             expand / collapse tool results
  PgUp / PgDn        scroll · Home/End when input is empty
  Ctrl+N             new conversation
  Ctrl+C             stop, or clear input; again to quit
  Ctrl+Q             quit

Permission prompt
  arrows + Enter, or Y = yes · A = don't ask again · N = no"""

_STYLE_CACHE = {}


def S(fg=TEXT, bg=BG, bold=False, dim=False, reverse=False, underline=False):
    """Build (and cache) an ANSI style string with explicit colors."""
    key = (fg, bg, bold, dim, reverse, underline)
    cached = _STYLE_CACHE.get(key)
    if cached is not None:
        return cached
    parts = []
    if fg:
        r, g, b = int(fg[1:3], 16), int(fg[3:5], 16), int(fg[5:7], 16)
        parts.append(f"\x1b[38;2;{r};{g};{b}m")
    if bg:
        r, g, b = int(bg[1:3], 16), int(bg[3:5], 16), int(bg[5:7], 16)
        parts.append(f"\x1b[48;2;{r};{g};{b}m")
    if bold:
        parts.append("\x1b[1m")
    if dim:
        parts.append("\x1b[2m")
    if reverse:
        parts.append("\x1b[7m")
    if underline:
        parts.append("\x1b[4m")
    value = "".join(parts)
    _STYLE_CACHE[key] = value
    return value


# ---------------------------------------------------------------- text helpers
def char_width(ch):
    if ch in ("\u200b", "\u200d", "\ufe0e", "\ufe0f"):
        return 0
    o = ord(ch)
    if o < 32 or o == 127:
        return 0
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def disp_width(text):
    return sum(char_width(ch) for ch in text)


def clean_text(text):
    """Normalise newlines, tabs and control characters for terminal display."""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    out = []
    for ch in text:
        if ch == "\n":
            out.append("\n")
        elif ch == "\t":
            out.append("    ")
        elif ord(ch) < 32 or ord(ch) == 127:
            continue
        else:
            out.append(ch)
    return "".join(out)


def clip_plain(text, width):
    """Cut plain text to a cell width without adding an ellipsis."""
    width = max(0, int(width))
    out, used = [], 0
    for ch in text:
        cw = char_width(ch)
        if cw == 0:
            if out:
                out.append(ch)
            continue
        if used + cw > width:
            break
        out.append(ch)
        used += cw
    return "".join(out)


def fit_text(text, width, ellipsis="…"):
    """Fit single-line plain text into a cell width (adds an ellipsis if cut)."""
    text = clean_text(text).replace("\n", " ")
    width = max(0, int(width))
    if width == 0:
        return ""
    if disp_width(text) <= width:
        return text
    ew = disp_width(ellipsis) if ellipsis else 0
    if width <= ew:
        return clip_plain(text, width)
    return clip_plain(text, width - ew) + ellipsis


def pad_text(text, width):
    return text + " " * max(0, width - disp_width(text))


def fit_segments(segs, width, ellipsis="…"):
    """Truncate a list of (text, style) segments to a cell width."""
    width = max(0, int(width))
    if width <= 0:
        return []
    total = sum(disp_width(t) for t, _ in segs)
    if total <= width:
        return list(segs)
    ew = disp_width(ellipsis) if ellipsis else 0
    target = max(0, width - ew)
    out, used = [], 0
    for text, style in segs:
        if used >= target:
            break
        buf = []
        for ch in text:
            cw = char_width(ch)
            if cw == 0:
                if buf:
                    buf.append(ch)
                continue
            if used + cw > target:
                break
            buf.append(ch)
            used += cw
        if buf:
            out.append(("".join(buf), style))
        if used >= target:
            break
    if ellipsis:
        last_style = segs[-1][1] if segs else ""
        out.append((ellipsis, last_style))
    return out


def wrap_plain(text, width):
    """Wrap plain text into lines of at most `width` cells (keeps blank lines)."""
    width = max(1, int(width))
    lines = []
    for para in clean_text(text).split("\n"):
        if para == "":
            lines.append("")
            continue
        cur, curw = [], 0
        for ch in para:
            cw = char_width(ch)
            if cw == 0:
                if cur:
                    cur.append(ch)
                continue
            if curw + cw > width and cur:
                lines.append("".join(cur))
                cur, curw = [], 0
            cur.append(ch)
            curw += cw
        lines.append("".join(cur))
    return lines or [""]


def wrap_words(text, width):
    """Wrap prose at word boundaries (falls back to cutting very long words)."""
    width = max(1, int(width))
    out = []
    for para in clean_text(text).split("\n"):
        if para == "":
            out.append("")
            continue
        cur = ""
        for word in para.split(" "):
            if word == "":
                continue
            if not cur:
                cur = word
            elif disp_width(cur) + 1 + disp_width(word) <= width:
                cur = cur + " " + word
            else:
                out.append(cur)
                cur = word
            while disp_width(cur) > width:
                piece = clip_plain(cur, width)
                if not piece:
                    break
                out.append(piece)
                cur = cur[len(piece):]
        out.append(cur)
    return out or [""]


def wrap_line_keep_indent(src, width):
    """Word-wrap one line, keeping its leading spaces on the first and later lines."""
    width = max(4, int(width))
    src = src.rstrip()
    if not src.strip():
        return [""]
    stripped = src.lstrip(" ")
    lead = src[: len(src) - len(stripped)]
    lead_w = disp_width(lead)
    avail = width - lead_w
    if avail < 12:
        return wrap_plain(src, width)
    parts = wrap_words(stripped, avail)
    return [lead + parts[0]] + [" " * lead_w + p for p in parts[1:]]


def wrap_keep(text, width):
    """Word-wrap multi-line text, keeping every source line and its indentation."""
    out = []
    for src in clean_text(text).split("\n"):
        out.extend(wrap_line_keep_indent(src, width))
    return out or [""]


def wrap_offsets(text, width):
    """Wrap composer text; return [(line_text, start_index, end_index), ...]."""
    width = max(1, int(width))
    lines = []
    cur, curw = [], 0
    line_start = 0
    for i, ch in enumerate(text):
        if ch == "\n":
            lines.append(("".join(cur), line_start, i))
            cur, curw = [], 0
            line_start = i + 1
            continue
        cw = char_width(ch)
        if cw == 0:
            if cur:
                cur.append(ch)
            continue
        if curw + cw > width and cur:
            lines.append(("".join(cur), line_start, i))
            cur, curw = [], 0
            line_start = i
        cur.append(ch)
        curw += cw
        if curw >= width:
            lines.append(("".join(cur), line_start, i + 1))
            cur, curw = [], 0
            line_start = i + 1
    if cur or not lines or line_start <= len(text):
        lines.append(("".join(cur), line_start, len(text)))
    return lines


def norm_rel(path):
    p = str(path).replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p


def fmt_tokens(n):
    try:
        n = int(n)
    except Exception:
        return "0"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def fmt_elapsed(seconds):
    s = max(0, int(seconds))
    if s < 60:
        return f"{s}s"
    return f"{s // 60}m {s % 60:02d}s"


def list_files_under(root, max_entries=400):
    """List files in the workspace (relative paths, '/' separators), ignoring junk folders."""
    entries = []
    try:
        root = Path(root)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.startswith("."))
            here = Path(dirpath)
            depth = len(here.relative_to(root).parts)
            if depth >= 3:
                dirnames[:] = []
            for name in sorted(filenames):
                if name.startswith("."):
                    continue
                entries.append(str((here / name).relative_to(root)).replace("\\", "/"))
                if len(entries) >= max_entries:
                    return entries
    except Exception:
        pass
    return entries


def check_ollama(host, model):
    try:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "message": ollama_error_text(exc, host, model)}
    names = [m.get("name", "") for m in data.get("models", [])]
    if model not in names and model + ":latest" not in names:
        return {
            "ok": False,
            "message": f"Model '{model}' is not installed in Ollama. Run: ollama pull {model}",
        }
    return {"ok": True, "message": f"{model} is ready"}


def chat_system_prompt(root, model):
    today = time.strftime("%A, %B %d, %Y")
    return (
        "You are AWT CODE, a helpful, honest AI assistant running locally on the user's "
        f"computer (model: {model} via Ollama). Today is {today}.\n\n"
        "You can hold a real conversation, explain ideas simply, and write or fix code. "
        "Be clear and direct, and use markdown code blocks with the language name for code. "
        "If you are unsure or do not know something, say so instead of making things up. "
        "Do not pretend to have done things you did not do.\n\n"
        f"The user's workspace folder is {root}. You are in chat mode, so you cannot "
        "read or change files yourself right now. If the user wants files edited, tests run "
        "or commands executed in that folder, tell them to switch to code mode "
        "(press Tab, or type /code followed by the task)."
    )


# ---------------------------------------------------------------- canvas
class Canvas:
    """A grid of characters + styles that can be rendered to one ANSI frame."""

    def __init__(self, w, h):
        self.w = max(1, int(w))
        self.h = max(1, int(h))
        self.base = S(TEXT, BG)
        self.chars = [[" "] * self.w for _ in range(self.h)]
        self.styles = [[self.base] * self.w for _ in range(self.h)]

    def put(self, x, y, text, style=None, max_w=None):
        if y < 0 or y >= self.h or not text or x >= self.w:
            return 0
        style = style or self.base
        limit = self.w if max_w is None else min(self.w, x + max_w)
        cx = x
        for ch in text:
            if ch == "\n":
                break
            cw = char_width(ch)
            if cw == 0:
                prev = cx - 1
                if prev >= 0 and self.chars[y][prev] == "":
                    prev -= 1
                if prev >= 0:
                    self.chars[y][prev] += ch
                continue
            if cx < 0:
                cx += cw
                continue
            if cx + cw > limit:
                break
            self.chars[y][cx] = ch
            self.styles[y][cx] = style
            if cw == 2 and cx + 1 < self.w:
                self.chars[y][cx + 1] = ""
                self.styles[y][cx + 1] = style
            cx += cw
        return max(0, min(cx, limit) - x)

    def to_ansi(self):
        out = ["\x1b[?2026h"]
        for y in range(self.h):
            out.append(f"\x1b[{y + 1};1H")
            crow, srow = self.chars[y], self.styles[y]
            cur_style = None
            buf = []
            x = 0
            while x < self.w:
                ch = crow[x]
                stl = srow[x]
                if ch == "":
                    x += 1
                    continue
                if stl != cur_style:
                    if buf:
                        out.append("".join(buf))
                        buf = []
                    out.append("\x1b[0m" + stl)
                    cur_style = stl
                buf.append(ch)
                x += 1
            if buf:
                out.append("".join(buf))
            out.append("\x1b[0m\x1b[K")
        out.append("\x1b[?2026l")
        return "".join(out)

    def to_lines(self):
        """Plain text lines (used by tests)."""
        return ["".join(ch for ch in row if ch != "") for row in self.chars]

    def to_text(self):
        return "\n".join(self.to_lines())


def draw_segments(cv, x, y, segs, width):
    col, end = x, x + width
    for text, style in segs:
        if col >= end:
            break
        part = fit_segments([(text, style)], end - col, ellipsis="")
        if not part:
            break
        col += cv.put(col, y, part[0][0], style, max_w=end - col)


def put_center(cv, x, y, w, text, style):
    used = disp_width(text)
    start = x + max(0, (w - used) // 2)
    cv.put(start, y, text, style, max_w=w - (start - x))


# ---------------------------------------------------------------- block renderers
def tool_head(tool, args):
    """Map the agent's tool names onto a short label + summary."""
    args = args if isinstance(args, dict) else {}
    if tool == "read_file":
        return "Read", str(args.get("path") or ".")
    if tool == "list_files":
        return "List", str(args.get("path") or ".")
    if tool == "search_files":
        pat = str(args.get("pattern") or "")
        return "Search", f'"{pat}" in {args.get("path") or "."}'
    if tool == "write_file":
        return "Write", str(args.get("path") or "")
    if tool == "append_file":
        return "Append", str(args.get("path") or "")
    if tool == "edit_file":
        path = str(args.get("path") or "")
        if args.get("start") is not None and args.get("end") is not None and args.get("old") is None:
            return "Edit", f"{path} lines {args.get('start')}-{args.get('end')}"
        return "Edit", path
    if tool == "run_command":
        return "Bash", str(args.get("command") or "")
    try:
        return tool, json.dumps(args, ensure_ascii=False)
    except Exception:
        return tool, str(args)


def tool_head_lines(name, summary, width):
    """' ▸ Name(args)' with wrapping aligned under the arguments."""
    bullet = [(" ", S()), ("▸ ", S(ACCENT, bold=True))]
    summary = clean_text(summary).replace("\n", " ").strip()
    name_w = disp_width(name)
    if not summary:
        return [bullet + [(name + "()", S(TEXT, bold=True))]]
    avail = max(12, width - name_w - 5)
    parts = wrap_words(summary, avail)
    hang = " " * (name_w + 4)
    lines = []
    for i, part in enumerate(parts):
        if i == 0:
            segs = list(bullet) + [(name + "(", S(TEXT, bold=True)), (part, S(MUTED))]
        else:
            segs = [(hang, S()), (part, S(MUTED))]
        if i == len(parts) - 1:
            segs.append((")", S(DIM)))
        lines.append(segs)
    return lines


def obs_lines(text, is_error, width, expanded, placeholder=None):
    """Render a tool result as '  ⎿  ...' lines (a short preview, or all of it)."""
    elbow = "  ⎿  "
    content_w = max(8, width - 1 - len(elbow) - 1)
    elbow_style = S(DIM)
    if placeholder is not None:
        return [[(" ", S()), (elbow, elbow_style), (placeholder, S(DIM))]]
    content_style = S(RED_SOFT) if is_error else S(OBS)
    raw = clean_text("" if text is None else str(text)).rstrip("\n")
    if not raw.strip():
        raw = "(no output)"
    wrapped = []
    for src_line in raw.split("\n"):
        if src_line.strip() == "":
            wrapped.append("")
        else:
            wrapped.extend(wrap_words(src_line, content_w))
    if not wrapped:
        wrapped = ["(no output)"]
    limit = OBS_EXPANDED_LINES if expanded else OBS_PREVIEW_LINES
    shown = wrapped[:limit]
    hidden = len(wrapped) - len(shown)
    out = []
    for i, wl in enumerate(shown):
        if i == 0:
            out.append([(" ", S()), (elbow, elbow_style), (wl, content_style)])
        else:
            out.append([(" ", S()), (" " * len(elbow), S()), (wl, content_style)])
    if hidden > 0:
        if expanded:
            more = f"… +{hidden} more lines"
        else:
            more = f"… +{hidden} lines (ctrl+o to expand)"
        out.append([(" ", S()), (" " * len(elbow), S()), (more, S(FAINT))])
    return out


def step_lines(block, width, snap, expanded):
    out = []
    tool = str(block.get("tool") or "?")
    args = block.get("args") if isinstance(block.get("args"), dict) else {}
    thought = str(block.get("thought") or "").strip()
    if thought and tool != "(invalid reply)":
        for wl in wrap_keep(thought, max(8, width - 4)):
            out.append([("   ", S()), (wl, S(MUTED))])
    if tool == "(invalid reply)":
        out.append([(" ", S()), ("▸ ", S(AMBER, bold=True)), ("(invalid reply)", S(AMBER, bold=True))])
        note = str(block.get("note") or "The model's reply was not valid JSON — asking it to try again.")
        for wl in wrap_keep(note, max(8, width - 9)):
            out.append([("   ", S()), ("⎿  ", S(DIM)), (wl, S(DIM))])
        return out
    name, summary = tool_head(tool, args)
    out.extend(tool_head_lines(name, summary, width))
    note = str(block.get("note") or "").strip()
    if note:
        for wl in wrap_keep(note, max(8, width - 9)):
            out.append([("   ", S()), ("⎿  ", S(DIM)), (wl, S(DIM))])
    obs = block.get("obs")
    if obs is not None:
        out.extend(obs_lines(obs, bool(block.get("obs_error")), width, expanded))
    elif snap.get("pending") is not None:
        out.extend(obs_lines(None, False, width, expanded, placeholder="Waiting for permission…"))
    elif snap.get("running") and not snap.get("stopping"):
        out.extend(obs_lines(None, False, width, expanded, placeholder="Running…"))
    return out


def user_lines(block, width):
    text = str(block.get("text") or "")
    wrapped = wrap_keep(text, max(8, width - 4)) or [""]
    out = []
    for i, wl in enumerate(wrapped):
        if i == 0:
            out.append([(" ", S()), ("> ", S(DIM, bold=True)), (wl, S(TEXT))])
        else:
            out.append([("   ", S()), (wl, S(TEXT))])
    return out


def inline_md_segments(src, base_style, bold_style=None, code_style=None):
    """Turn **bold** and `code` spans in one line into styled segments."""
    bold_style = bold_style or base_style
    code_style = code_style or base_style
    out = []
    for tok in re.split(r"(\*\*[^*\n]+\*\*|`[^`\n]+`)", src):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            out.append((tok[2:-2], bold_style))
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            out.append((tok[1:-1], code_style))
        else:
            out.append((tok, base_style))
    return out


def reply_rows(text, width):
    """Light markdown rendering for assistant replies -> rows of styled segments."""
    text = clean_text(text).strip("\n")
    if not text.strip():
        return []
    width = max(12, int(width))
    rows = []
    in_code = False
    for src in text.split("\n"):
        stripped = src.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            if stripped == "":
                rows.append([])
                continue
            for wl in wrap_plain(src, max(8, width - 2)):
                rows.append([("  " + wl, S(TEXT))])
            continue
        lead = src[: len(src) - len(src.lstrip(" "))]
        body = src.lstrip(" ")
        heading = False
        if body.startswith("- ") or body.startswith("* "):
            src = lead + "• " + body[2:]
        elif body.startswith("#"):
            hashes = len(body) - len(body.lstrip("#"))
            rest = body[hashes:]
            if rest.startswith(" ") and rest.strip():
                src = lead + rest.strip()
                heading = True
        for wl in wrap_line_keep_indent(src, max(8, width)):
            if heading:
                rows.append(inline_md_segments(wl, S(TEXT, bold=True), S(TEXT, bold=True), S(CODE_INLINE, bold=True)))
            else:
                rows.append(inline_md_segments(wl, S(TEXT), S(TEXT, bold=True), S(CODE_INLINE)))
    return rows


def reply_lines(text, width):
    """Render an assistant reply beginning with the blue '◆' bullet."""
    rows = reply_rows(text, max(8, width - 4))
    if not rows:
        return []
    out = []
    for i, row in enumerate(rows):
        if not row:
            out.append([])
        elif i == 0:
            out.append([(" ", S()), ("◆ ", S(ACCENT, bold=True))] + row)
        else:
            out.append([("   ", S())] + row)
    return out


def final_lines(block, width):
    text = str(block.get("text") or "Done.").strip() or "Done."
    return reply_lines(text, width)


def chat_lines(block, width):
    out = []
    text = str(block.get("text") or "")
    err = block.get("error")
    if text.strip():
        out.extend(reply_lines(text, width))
        if block.get("interrupted"):
            out.append([(" ", S()), ("  ⎿  ", S(DIM)), ("Interrupted", S(DIM))])
    if err:
        for i, wl in enumerate(wrap_keep(str(err), max(8, width - 5))):
            if i == 0:
                out.append([(" ", S()), ("✗ ", S(RED, bold=True)), (wl, S(RED_SOFT))])
            else:
                out.append([("   ", S()), (wl, S(RED_SOFT))])
    return out


NOTICE_LOOK = {
    "note": ("·", DIM, MUTED),
    "warn": ("!", AMBER, AMBER),
    "error": ("✗", RED, RED_SOFT),
    "ok": ("✓", GREEN, MUTED),
}


def notice_lines(block, width):
    glyph, gcol, tcol = NOTICE_LOOK.get(str(block.get("level") or "note"), NOTICE_LOOK["note"])
    text = str(block.get("text") or "")
    out = []
    for i, wl in enumerate(wrap_keep(text, max(8, width - 4))):
        if i == 0:
            out.append([(" ", S()), (glyph + " ", S(gcol, bold=True)), (wl, S(tcol))])
        else:
            out.append([("   ", S()), (wl, S(tcol))])
    return out


def info_lines(block, width):
    # Pre-formatted command output (/help, /status, /files): keep the spacing as written.
    text = str(block.get("text") or "")
    out = []
    for wl in wrap_plain(text, max(8, width - 4)):
        out.append([("   ", S()), (wl, S(MUTED))])
    return out


def welcome_lines(block, width, app):
    """Compact start-up info (shown in transcript when conversation starts)."""
    m = " "
    inner = max(8, width - 2)
    lines = []
    label_w = 7
    value_w = max(10, inner - 2 - label_w)
    for label, value in (("model", f"{app.model}  -  local via Ollama"),):
        for i, wl in enumerate(wrap_keep(value, value_w)):
            if i == 0:
                lines.append([(m + "  ", S()), (pad_text(label, label_w), S(DIM)), (wl, S(MUTED))])
            else:
                lines.append([(m + "  ", S()), (" " * label_w, S()), (wl, S(MUTED))])
    o = app.ollama
    if o is None:
        lines.append([(m + "  ", S()), (pad_text("ollama", label_w), S(DIM)), ("checking...", S(DIM))])
    elif o.get("ok"):
        lines.append([(m + "  ", S()), (pad_text("ollama", label_w), S(DIM)), ("ready", S(GREEN))])
    else:
        lines.append([(m + "  ", S()), (pad_text("ollama", label_w), S(DIM)), ("offline", S(RED))])
        msg = str(o.get("message") or "Cannot reach Ollama.")
        for wl in wrap_keep(msg, value_w):
            lines.append([(m + "  ", S()), (" " * label_w, S()), (wl, S(RED_SOFT))])
    lines.append([])
    hint = "/help for commands  -  Tab switches between chat and code"
    for wl in wrap_keep(hint, inner - 2):
        lines.append([(m + "  ", S()), (wl, S(DIM))])
    return lines

def block_to_lines(block, width, app, snap):
    kind = block.get("kind")
    if kind == "welcome":
        return welcome_lines(block, width, app)
    if kind == "user":
        return user_lines(block, width)
    if kind == "step":
        return step_lines(block, width, snap, bool(snap.get("expand")))
    if kind == "final":
        return final_lines(block, width)
    if kind == "chat":
        return chat_lines(block, width)
    if kind == "notice":
        return notice_lines(block, width)
    if kind == "info":
        return info_lines(block, width)
    return []


def get_transcript_lines(app, width, snap):
    o = app.ollama
    okey = None if o is None else bool(o.get("ok"))
    key = (app.blocks_version, width, bool(snap.get("expand")), okey, bool(snap.get("pending")), bool(snap.get("running")))
    if app._line_cache[0] == key:
        return app._line_cache[1]
    lines = []
    for block in app.blocks:
        blines = block_to_lines(block, width, app, snap)
        if not blines:
            continue
        if lines:
            lines.append([])
        lines.extend(blines)
    app._line_cache = (key, lines)
    return lines


# ---------------------------------------------------------------- permission box
def permission_title(action):
    """Turn the agent's action string into (title, target, kind)."""
    a = str(action or "").strip()
    low = a.lower()
    if low == "run command":
        return "Bash command", "", "command"
    for prefix, title, kind in (
        ("overwrite file ", "Overwrite file", "write"),
        ("create file ", "Create file", "write"),
        ("append to file ", "Append to file", "write"),
        ("edit file ", "Edit file", "edit"),
    ):
        if low.startswith(prefix):
            return title, a[len(prefix):].strip(), kind
    return (a[:1].upper() + a[1:]) if a else "Permission", "", "generic"


def diff_rows(sign, text, sign_style, text_style, inner_w):
    avail = max(8, inner_w - 2)
    parts = [""] if not text.strip() else wrap_plain(text, avail)
    rows = []
    for i, part in enumerate(parts):
        if i == 0:
            rows.append([(sign + " ", sign_style), (part, text_style)])
        else:
            rows.append([("  ", text_style), (part, text_style)])
    return rows


def permission_box_lines(pending, width, height):
    """Build the 'Do you want to proceed?' box as styled segment lines."""
    action = str(pending.get("action") or "")
    detail = str(pending.get("detail") or "")
    choice = int(pending.get("choice") or 0)
    title, target, kind = permission_title(action)
    box_w = max(40, min(int(width), 86))
    inner_w = box_w - 4
    border = S(BOX_LINE, PANEL)
    base = S(TEXT, PANEL)

    def add(segs):
        used = sum(disp_width(t) for t, _ in segs)
        if used > inner_w:
            segs = fit_segments(segs, inner_w)
        rows.append(list(segs))

    rows = []
    # Title (+ the file being touched, for file actions)
    tsegs = [(title, S(TEXT, PANEL, bold=True))]
    if target:
        tsegs.append(("  " + target, S(DIM, PANEL)))
    add(fit_segments(tsegs, inner_w))

    # Detail lines
    detail_rows = []
    if kind == "command":
        for wl in wrap_keep(detail, max(8, inner_w - 2)):
            detail_rows.append([("  " + wl, S(TEXT, PANEL))] if wl else [])
    elif kind == "edit":
        mode = None
        for ln in clean_text(detail).split("\n"):
            if ln.strip() == "REMOVE:":
                mode = "rem"
                continue
            if ln.strip() == "ADD:":
                mode = "add"
                continue
            if mode == "rem":
                detail_rows.extend(diff_rows("-", ln, S(RED, PANEL, bold=True), S(RED_SOFT, PANEL), inner_w))
            elif mode == "add":
                detail_rows.extend(diff_rows("+", ln, S(GREEN, PANEL, bold=True), S(GREEN_SOFT, PANEL), inner_w))
            elif ln.strip():
                detail_rows.append([("  " + fit_text(ln, inner_w - 2), S(DIM, PANEL))])
    elif kind == "write":
        dlines = clean_text(detail).split("\n")
        if dlines and dlines[0].strip():
            detail_rows.append([("  " + fit_text(dlines[0], inner_w - 2), S(DIM, PANEL))])
        for ln in dlines[1:]:
            if ln.strip() == "...":
                detail_rows.append([("  …", S(FAINT, PANEL))])
            elif ln.strip() == "":
                detail_rows.append([])
            else:
                for wl in wrap_plain(ln, max(8, inner_w - 2)):
                    detail_rows.append([("  " + wl, S(MUTED, PANEL))])
    else:
        for wl in wrap_keep(detail, max(8, inner_w - 2)):
            detail_rows.append([("  " + wl, S(MUTED, PANEL))] if wl else [])

    budget = max(2, min(5, int(height) - 24))
    if len(detail_rows) > budget:
        hidden = len(detail_rows) - (budget - 1)
        detail_rows = detail_rows[: budget - 1]
        detail_rows.append([(f"  … +{hidden} " + ("line" if hidden == 1 else "lines"), S(FAINT, PANEL))])
    for r in detail_rows:
        rows.append(r)

    rows.append([])
    add([("Do you want to proceed?", S(TEXT, PANEL, bold=True))])
    options = [
        "1. Yes",
        "2. Yes, and don't ask again this session",
        "3. No  (esc)",
    ]
    for i, label in enumerate(options):
        if i == choice:
            rows.append([("❯ ", S(ACCENT, PANEL, bold=True)), (label, S(TEXT, PANEL, bold=True))])
        else:
            rows.append([("  ", base), (label, S(MUTED, PANEL))])

    top = "╭" + "─" * (box_w - 2) + "╮"
    bot = "╰" + "─" * (box_w - 2) + "╯"
    out = [[(top, border)]]
    for r in rows:
        used = sum(disp_width(t) for t, _ in r)
        inner = list(r)
        if used < inner_w:
            inner.append((" " * (inner_w - used), base))
        out.append([("│", border), (" ", base)] + inner + [(" ", base), ("│", border)])
    out.append([(bot, border)])
    return out


# ---------------------------------------------------------------- prompt / status / frame
def composer_lines(app, W, snap):
    """Return (lines, cursor) for the input area. cursor = (row, col, char, at_end) or None."""
    text_w = max(8, W - 4)  # 1 space margin + "❯ " + 1 space right margin
    if snap["pending"] is not None:
        return [[(" ❯ ", S(FAINT, bold=True)), ("Waiting for your answer…", S(DIM))]], None
    if snap["running"]:
        if snap["stopping"]:
            msg = "Stopping…"
        elif snap["mode"] == "chat":
            msg = "AWT CODE is replying…"
        else:
            msg = "AWT CODE is working…"
        return [[(" ❯ ", S(FAINT, bold=True)), (msg, S(DIM))]], None
    text = "".join(app.input_chars)
    if not text:
        ph = "Ask a question, or describe a coding task…"
        line = [(" ❯ ", S(ACCENT, bold=True)), (" ", S(BG, ACCENT)), (" " + fit_text(ph, max(1, text_w - 2)), S(FAINT))]
        return [line], None
    wrapped = wrap_offsets(text, text_w)
    cur = 0
    for i, (_ln, start, _end) in enumerate(wrapped):
        if start <= app.cursor:
            cur = i
    first = max(0, cur - (MAX_COMPOSER_LINES - 1)) if cur >= MAX_COMPOSER_LINES else 0
    shown = wrapped[first:first + MAX_COMPOSER_LINES]
    lines = []
    for j, (ln_text, _start, _end) in enumerate(shown):
        prefix = (" ❯ ", S(ACCENT, bold=True)) if (first + j) == 0 else ("   ", S())
        lines.append([prefix, (ln_text, S(TEXT))])
    cur_line_text, cur_start, _cur_end = wrapped[cur]
    col = disp_width(text[cur_start:app.cursor])
    ch = ""
    used = 0
    for c in cur_line_text:
        if used == col:
            ch = c
            break
        used += char_width(c)
    cursor = (cur - first, 3 + col, ch, ch == "")
    return lines, cursor


def status_bar(app, W, snap, now):
    """Return (left_segments, right_segments, right_x) for the bottom status line."""
    if app.toast_msg and now < app.toast_until:
        col = {"info": MUTED, "warn": AMBER, "error": RED, "ok": GREEN}.get(app.toast_level, MUTED)
        left = [(" " + app.toast_msg, S(col, bold=app.toast_level in ("warn", "error")))]
    elif snap["pending"] is not None:
        left = [(" ↑/↓ + Enter · Y yes · N no", S(DIM))]
    elif snap["running"]:
        left = [(" Esc to interrupt", S(DIM))]
    elif app.scroll > 0:
        left = [(" ↑ scrolled · PgDn to follow", S(MUTED))]
    else:
        left = [(" /help for commands", S(DIM))]

    mode_txt = "chat mode" if snap["mode"] == "chat" else "code mode"
    if snap["auto_approve"]:
        right = [("auto-accept on", S(AMBER, bold=True))]
    else:
        right = [("auto-accept off", S(DIM))]
    right += [(" · ", S(FAINT)), (mode_txt, S(ACCENT, bold=True)), (" ", S())]
    rw = sum(disp_width(t) for t, _ in right)
    rx = max(0, W - rw)
    lw = sum(disp_width(t) for t, _ in left)
    if lw > rx - 1:
        left = fit_segments(left, max(0, rx - 1))
    return left, right, rx


def spinner_line(app, snap, now):
    """The blue '⠋ Thinking… (esc to interrupt · 3s)' line; None when idle."""
    if not snap["running"] or snap["pending"] is not None:
        return None
    frame = SPINNER_FRAMES[int(now / SPINNER_FRAME_SECS) % len(SPINNER_FRAMES)]
    if snap["stopping"]:
        verb = "Stopping…"
    elif snap["mode"] == "chat":
        verb = "Responding…" if snap["stream_has_text"] else "Thinking…"
    else:
        verb = "Thinking…" if snap["thinking"] else "Working…"
    elapsed = max(0, now - (app.turn_start or now))
    meta = [f"esc to interrupt · {fmt_elapsed(elapsed)}"]
    if snap["mode"] == "chat" and snap["tokens"] > 0:
        meta.append(f"↓ {fmt_tokens(snap['tokens'])} tokens")
    return [
        (" ", S()),
        (frame + " ", S(ACCENT, bold=True)),
        (verb, S(ACCENT, bold=True)),
        ("  (" + " · ".join(meta) + ")", S(DIM)),
    ]


def is_landing(app, snap):
    """True for the empty start screen (big logo + centered prompt)."""
    if app.input_chars:
        return False
    if snap["running"] or snap["pending"] is not None:
        return False
    for b in app.blocks:
        if b.get("kind") not in ("welcome",):
            # any real conversation/notice means we've left landing
            if b.get("kind") in ("user", "chat", "step", "final", "info", "notice"):
                return False
    return True


def landing_layout(app, W, H, snap, now):
    """Centered landing screen: ASCII AWT CODE logo + narrow prompt + hint."""
    cv = Canvas(W, H)

    # build composer (narrower)
    box_w = max(30, min(60, W - 10))
    inner_w = box_w  # text area inside rules
    # composer_lines uses W for width; we'll render manually for landing
    text_w = max(8, inner_w - 4)
    text = "".join(app.input_chars)
    if not text:
        ph = "Ask a question, or describe a coding task..."
        # cursor on empty placeholder
        comp_rows = [[(" > ", S(ACCENT, bold=True)), (" " + fit_text(ph, max(1, text_w - 2)), S(FAINT))]]
        cursor = None
        # show a blinking-style cursor at start
        comp_rows = [[(" > ", S(ACCENT, bold=True)), (" ", S(BG, ACCENT)), (" " + fit_text(ph, max(1, text_w - 2)), S(FAINT))]]
        cursor = (0, 3, " ", True)
    else:
        wrapped = wrap_offsets(text, text_w)
        cur = 0
        for i, (_ln, start, _end) in enumerate(wrapped):
            if start <= app.cursor:
                cur = i
        first = max(0, cur - (MAX_COMPOSER_LINES - 1)) if cur >= MAX_COMPOSER_LINES else 0
        shown = wrapped[first:first + MAX_COMPOSER_LINES]
        comp_rows = []
        for j, (ln_text, _start, _end) in enumerate(shown):
            prefix = (" > ", S(ACCENT, bold=True)) if (first + j) == 0 else ("   ", S())
            comp_rows.append([prefix, (ln_text, S(TEXT))])
        cur_line_text, cur_start, _cur_end = wrapped[cur]
        col = disp_width(text[cur_start:app.cursor])
        ch = ""
        used = 0
        for c in cur_line_text:
            if used == col:
                ch = c
                break
            used += char_width(c)
        cursor = (cur - first, 3 + col, ch, ch == "")

    # logo
    logo = LOGO_LINES[:]
    logo_w = max((len(l) for l in logo), default=0)
    block_h = len(logo) + 2 + (1 + len(comp_rows) + 1) + 2  # logo + gap + top rule+rows+bot rule + gap+hint
    # place slightly below vertical center
    top = max(1, (H - block_h) // 2 + 1)
    # but keep room for status bar
    top = min(top, max(1, H - block_h - 2))

    x_logo = max(0, (W - logo_w) // 2)
    y = top
    for line in logo:
        put_center(cv, 0, y, W, line, S(ACCENT, bold=True))
        y += 1
    y += 1  # gap

    # centered input box
    x_box = max(0, (W - box_w) // 2)
    rule = "\u2500" * box_w
    cv.put(x_box, y, rule, S(RULE, BG))
    y += 1
    for i, row in enumerate(comp_rows):
        # draw row inside box area
        draw_segments(cv, x_box, y, row, box_w)
        # fill rest of box width
        used = sum(disp_width(t) for t, _ in row)
        if used < box_w:
            cv.put(x_box + used, y, " " * (box_w - used), S(TEXT, BG))
        y += 1
    cv.put(x_box, y, rule, S(RULE, BG))
    rule_y = y
    input_top = rule_y - len(comp_rows)
    y += 1

    # cursor
    if cursor is not None and snap["pending"] is None and not snap["running"]:
        cy, cx, ch, _empty = cursor
        ch2 = ch if (ch and ch.strip()) else " "
        cv.put(x_box + cx, input_top + cy, ch2, S(BG, ACCENT, bold=True))

    # hint below box
    mode_txt = "chat" if snap["mode"] == "chat" else "code"
    hint = f"press Tab to change mode  \u00b7  {mode_txt} mode"
    put_center(cv, 0, y + 0, W, fit_text(hint, max(10, W - 4), ellipsis=""), S(DIM))

    # status bar at bottom
    left, right, rx = status_bar(app, W, snap, now)
    draw_segments(cv, 0, H - 1, left, max(0, rx - 1))
    draw_segments(cv, rx, H - 1, right, W - rx)
    return cv


def render_frame(app, W, H, now=None):
    """Draw the whole window (pure: reads app state, returns a Canvas)."""
    W = max(1, int(W))
    H = max(1, int(H))
    now = time.monotonic() if now is None else float(now)
    cv = Canvas(W, H)
    if W < MIN_W or H < MIN_H:
        msg = [
            ("AWT CODE", S(ACCENT, bold=True)),
            ("", None),
            (f"Please make this window a little bigger (at least {MIN_W} × {MIN_H}).", S(MUTED)),
            (f"Now: {W} × {H}", S(DIM)),
        ]
        y = max(0, (H - len(msg)) // 2)
        for text, style in msg:
            if text:
                put_center(cv, 0, y, W, fit_text(text, max(4, W - 2), ellipsis=""), style or S())
            y += 1
        return cv

    snap = app.snapshot()
    if is_landing(app, snap):
        return landing_layout(app, W, H, snap, now)

    comp_lines, cursor = composer_lines(app, W, snap)
    perm_lines = permission_box_lines(snap["pending"], W, H) if snap["pending"] is not None else []

    # Transcript (plus the live spinner line at the end while working)
    all_lines = list(get_transcript_lines(app, W, snap))
    spin = spinner_line(app, snap, now)
    if spin is not None:
        if all_lines:
            all_lines.append([])
        all_lines.append(spin)
    total = len(all_lines)
    comp_h = 3 + len(comp_lines)  # top rule + input lines + bottom rule + status bar
    header_h = 1
    view_h = max(1, H - comp_h - len(perm_lines) - header_h)
    max_scroll = max(0, total - view_h)
    scroll = max(0, min(int(app.scroll), max_scroll))
    app.scroll = scroll
    app.max_scroll = max_scroll
    app.view_h = view_h
    app.page = max(3, view_h - 2)
    start = max(0, total - view_h - scroll)
    end = min(total, start + view_h)
    # small top-left header
    draw_segments(cv, 0, 0, [(" AWT CODE", S(ACCENT, bold=True))], W)
    for row, line in enumerate(all_lines[start:end], start=header_h):
        draw_segments(cv, 0, row, line, W)

    # Permission box sits right above the prompt
    y = view_h
    for pline in perm_lines:
        draw_segments(cv, 0, y, pline, W)
        y += 1

    # Prompt box: thin rule, input lines, thin rule, status bar
    comp_top = H - comp_h
    rule_style = S(RULE, BG)
    cv.put(0, comp_top, "─" * W, rule_style)
    for i, line in enumerate(comp_lines):
        draw_segments(cv, 0, comp_top + 1 + i, line, W)
    if cursor is not None and snap["pending"] is None and not snap["running"]:
        cy, cx, ch, _empty = cursor
        ch2 = ch if (ch and ch.strip()) else " "
        cv.put(cx, comp_top + 1 + cy, ch2, S(BG, ACCENT, bold=True))
    rule_y = comp_top + 1 + len(comp_lines)
    cv.put(0, rule_y, "─" * W, rule_style)
    left, right, rx = status_bar(app, W, snap, now)
    draw_segments(cv, 0, H - 1, left, max(0, rx - 1))
    draw_segments(cv, rx, H - 1, right, W - rx)
    return cv


# ---------------------------------------------------------------- app state
class TuiApp:
    """All UI + worker state. Terminal-independent so it can be tested headless."""

    def __init__(self, root, model=DEFAULT_MODEL, host=DEFAULT_HOST, auto_approve=False,
                 max_steps=12, temperature=0.2, num_ctx=4096, edit_tests=False,
                 mode="chat", chat_temperature=0.5, start_health=True):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise SystemExit(f"Workspace folder does not exist: {self.root}")
        self.model = model
        self.host = host.rstrip("/")
        self.auto_approve = bool(auto_approve)
        self.max_steps = max_steps
        self.temperature = temperature
        self.chat_temperature = chat_temperature
        self.num_ctx = num_ctx
        self.edit_tests = bool(edit_tests)
        self.mode = mode if mode in ("code", "chat") else "code"

        # shared with worker threads (guarded by self.lock)
        self.lock = threading.RLock()
        self.queue = queue.Queue()
        self.running = False
        self.cancel_event = threading.Event()
        self.agent = None
        self.pending = None
        self.perm_event = None
        self.perm_result = False
        self.ollama = None
        self.thinking = False
        self.stopping = False
        self.turn_kind = None
        self.turn_start = 0.0
        self.stream_chars = 0
        self.chat_tokens = 0
        self.health_stop = threading.Event()

        # main-thread state
        self.blocks = [{"kind": "welcome"}]
        self.blocks_version = 0
        self.step_blocks = {}
        self.chat_block = None
        self.chat_user_text = ""
        self.chat_pairs = []
        self.changed_files = set()
        self.files = list_files_under(self.root)
        self.input_chars = []
        self.cursor = 0
        self.scroll = 0
        self.max_scroll = 0
        self.view_h = 20
        self.page = 10
        self.perm_choice = 0
        self._was_pending = False
        self.toast_msg = None
        self.toast_level = "info"
        self.toast_until = 0.0
        self.expand_results = False
        self.ollama_warned = False
        self.quit = False
        self.dirty = True
        self.last_w = 120
        self.last_h = 34
        self._line_cache = (None, None)

        if start_health:
            threading.Thread(target=self._health_loop, daemon=True).start()

    # ------------------------------------------------------------ shared state
    def snapshot(self):
        with self.lock:
            pending = dict(self.pending) if self.pending is not None else None
            if pending is not None:
                pending["choice"] = self.perm_choice
            tokens = self.chat_tokens or (max(1, self.stream_chars // 4) if self.stream_chars else 0)
            return {
                "running": self.running,
                "pending": pending,
                "stopping": self.stopping,
                "auto_approve": self.auto_approve,
                "ollama": dict(self.ollama) if isinstance(self.ollama, dict) else self.ollama,
                "thinking": self.thinking,
                "mode": self.mode,
                "stream_has_text": self.stream_chars > 0,
                "tokens": tokens,
                "expand": self.expand_results,
            }

    def post(self, kind, payload=None):
        self.queue.put((kind, payload))

    def _on_agent_event(self, event):
        self.post("event", event)

    def _health_loop(self):
        while not self.health_stop.is_set():
            status = check_ollama(self.host, self.model)
            self.post("health", status)
            if self.health_stop.wait(25):
                break

    # ------------------------------------------------------------ worker threads
    def request_permission(self, action, detail):
        """Agent thread: show the permission box and wait until the user answers."""
        with self.lock:
            if self.cancel_event.is_set():
                return False
            ev = threading.Event()
            self.perm_event = ev
            self.perm_result = False
            self.pending = {"action": str(action), "detail": str(detail)}
        self.post("wake")
        ev.wait()
        with self.lock:
            return bool(self.perm_result)

    def _run_agent(self, agent, task):
        try:
            agent.run_task(task)
        except Exception as exc:
            self.post("event", {"type": "error", "message": f"Agent crashed: {exc}"})
        finally:
            self.post("done", {"kind": "code"})

    def _run_chat(self, messages):
        """Chat thread: stream a reply from Ollama and post pieces to the queue."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": self.chat_temperature,
                "num_ctx": self.num_ctx,
                "num_predict": 900,
            },
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw in resp:
                    if self.cancel_event.is_set():
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if "error" in obj:
                        raise RuntimeError(str(obj["error"]))
                    piece = obj.get("message", {}).get("content", "")
                    if piece:
                        self.post("chat_delta", {"text": piece})
                    if obj.get("done"):
                        self.post("chat_stats", {"tokens": int(obj.get("eval_count") or 0)})
                        break
        except Exception as exc:
            if not self.cancel_event.is_set():
                self.post("chat_error", {"message": ollama_error_text(exc, self.host, self.model)})
        finally:
            self.post("done", {"kind": "chat"})

    # ------------------------------------------------------------ starting turns
    def _chat_messages(self, text):
        msgs = [{"role": "system", "content": chat_system_prompt(self.root, self.model)}]
        budget = CHAT_HISTORY_CHARS
        picked = []
        for user, assistant in reversed(self.chat_pairs[-CHAT_PAIRS_KEPT:]):
            size = len(user) + len(assistant)
            if picked and size > budget:
                break
            budget -= size
            picked.append((user, assistant))
        for user, assistant in reversed(picked):
            msgs.append({"role": "user", "content": user})
            msgs.append({"role": "assistant", "content": assistant})
        msgs.append({"role": "user", "content": text})
        return msgs

    def start_chat(self, text):
        text = str(text or "").strip()
        if not text:
            return
        with self.lock:
            if self.running:
                self.toast("AWT CODE is already working — wait or press Esc to stop.")
                return
            self.cancel_event.clear()
            self.pending = None
            self.perm_event = None
            self.perm_result = False
            self._was_pending = False
            self.running = True
            self.thinking = True
            self.stopping = False
            self.turn_kind = "chat"
            self.turn_start = time.monotonic()
            self.stream_chars = 0
            self.chat_tokens = 0
            self.chat_user_text = text
            messages = self._chat_messages(text)
        block = {"kind": "chat", "text": "", "done": False, "error": None, "interrupted": False}
        self.chat_block = block
        self.blocks.append({"kind": "user", "text": text})
        self.blocks.append(block)
        self.input_chars = []
        self.cursor = 0
        self.scroll = 0
        self.touch()
        threading.Thread(target=self._run_chat, args=(messages,), daemon=True).start()

    def start_task(self, task):
        task = str(task or "").strip()
        if not task:
            return
        with self.lock:
            if self.running:
                self.toast("AWT CODE is already working — wait or press Esc to stop.")
                return
            self.cancel_event.clear()
            self.pending = None
            self.perm_event = None
            self.perm_result = False
            self._was_pending = False
            self.running = True
            self.thinking = False
            self.stopping = False
            self.turn_kind = "code"
            self.turn_start = time.monotonic()
            self.stream_chars = 0
            self.chat_tokens = 0
            agent = MiniCodeAgent(
                root=self.root, model=self.model, host=self.host,
                auto_approve=self.auto_approve, max_steps=self.max_steps,
                temperature=self.temperature, num_ctx=self.num_ctx,
                on_event=self._on_agent_event, approver=self.request_permission,
                should_stop=self.cancel_event.is_set, quiet=True,
            )
            agent.allow_test_edits = self.edit_tests
            self.agent = agent
        self.changed_files = set()
        self.chat_block = None
        self.blocks.append({"kind": "user", "text": task})
        self.input_chars = []
        self.cursor = 0
        self.scroll = 0
        self.perm_choice = 0
        self.touch()
        threading.Thread(target=self._run_agent, args=(agent, task), daemon=True).start()

    # ------------------------------------------------------------ controls
    def request_stop(self):
        with self.lock:
            if not self.running:
                return
            self.cancel_event.set()
            self.stopping = True
            if self.pending is not None and self.perm_event is not None:
                self.perm_result = False
                ev = self.perm_event
                self.perm_event = None
                self.pending = None
                ev.set()
        self._was_pending = False
        self.dirty = True

    def resolve_pending(self, allow, always=False):
        if always:
            self.set_auto(True)
        with self.lock:
            if self.pending is None or self.perm_event is None:
                return
            self.perm_result = bool(allow)
            ev = self.perm_event
            self.perm_event = None
            self.pending = None
        self._was_pending = False
        ev.set()
        self.dirty = True

    def set_auto(self, value, announce=True):
        value = bool(value)
        with self.lock:
            self.auto_approve = value
            if self.agent is not None:
                self.agent.auto_approve = value
        if announce:
            if value:
                self.blocks.append({"kind": "notice", "level": "warn",
                                    "text": "Auto-accept is on — AWT CODE will edit files and run commands without asking."})
            else:
                self.blocks.append({"kind": "notice", "level": "note",
                                    "text": "Auto-accept is off — AWT CODE will ask before edits and commands."})
            self.touch()
        else:
            self.dirty = True

    def toggle_auto(self):
        self.set_auto(not self.auto_approve)

    def set_mode(self, mode):
        if mode not in ("chat", "code") or mode == self.mode:
            return
        self.mode = mode
        # On the landing screen, keep it clean (the hint shows the mode).
        on_landing = (not self.input_chars) and all(b.get("kind") == "welcome" for b in self.blocks)
        if not on_landing:
            if mode == "chat":
                self.blocks.append({"kind": "notice", "level": "note",
                                    "text": "chat mode — plain conversation with live streaming replies."})
            else:
                self.blocks.append({"kind": "notice", "level": "note",
                                    "text": "code mode — AWT CODE can read, edit and run things in your workspace (asking first)."})
        self.touch()

    def new_chat(self):
        with self.lock:
            if self.running:
                self.toast("Wait for the current task to finish (or press Esc to stop) first.")
                return
            self.blocks = [{"kind": "welcome"}]
            self.blocks_version += 1
            self.step_blocks = {}
            self.chat_block = None
            self.chat_pairs = []
            self.pending = None
            self._was_pending = False
            self.thinking = False
            self.stopping = False
        self.changed_files = set()
        self.input_chars = []
        self.cursor = 0
        self.scroll = 0
        self.perm_choice = 0
        self.files = list_files_under(self.root)
        self.touch()

    def toast(self, message, seconds=5.0, level="info"):
        self.toast_msg = str(message)
        self.toast_level = level
        self.toast_until = time.monotonic() + seconds
        self.dirty = True

    def touch(self):
        self.blocks_version += 1
        self.dirty = True

    def shutdown(self):
        self.health_stop.set()
        with self.lock:
            self.cancel_event.set()
            if self.perm_event is not None:
                self.perm_result = False
                ev = self.perm_event
                self.perm_event = None
                self.pending = None
                ev.set()

    # ------------------------------------------------------------ queue handling
    def drain_queue(self):
        handled = False
        while True:
            try:
                kind, payload = self.queue.get_nowait()
            except queue.Empty:
                break
            handled = True
            if kind == "event":
                self._handle_agent_event(payload)
            elif kind == "chat_delta":
                self._handle_chat_delta(payload)
            elif kind == "chat_stats":
                self.chat_tokens = int((payload or {}).get("tokens") or 0)
                self.dirty = True
            elif kind == "chat_error":
                blk = self.chat_block
                if blk is not None:
                    blk["error"] = str((payload or {}).get("message") or "Ollama error.")
                self.touch()
            elif kind == "done":
                self._handle_done(payload or {})
            elif kind == "health":
                self._handle_health(payload)
            elif kind == "wake":
                self.dirty = True
        with self.lock:
            has_pending = self.pending is not None
        if has_pending and not self._was_pending:
            self.perm_choice = 0
            self.dirty = True
        self._was_pending = has_pending
        if handled:
            self.dirty = True

    def _handle_health(self, status):
        if not isinstance(status, dict):
            return
        prev_ok = self.ollama.get("ok") if isinstance(self.ollama, dict) else None
        with self.lock:
            self.ollama = status
        ok = bool(status.get("ok"))
        if ok:
            self.ollama_warned = False
        elif prev_ok is True and not self.ollama_warned:
            self.ollama_warned = True
            self.toast(status.get("message") or "Cannot reach Ollama.", 8.0, "error")
        if prev_ok != ok:
            self.blocks_version += 1
        self.dirty = True

    def _handle_chat_delta(self, payload):
        blk = self.chat_block
        if blk is None or blk.get("done") or self.cancel_event.is_set():
            return
        piece = str((payload or {}).get("text") or "")
        if not piece:
            return
        blk["text"] += piece
        self.stream_chars += len(piece)
        self.thinking = False
        self.touch()

    def _handle_agent_event(self, ev):
        if not isinstance(ev, dict):
            return
        typ = ev.get("type")
        if typ == "thinking":
            self.thinking = True
            self.dirty = True
        elif typ == "step":
            tool = ev.get("tool") or "?"
            args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
            block = {
                "kind": "step", "step": ev.get("step"), "thought": ev.get("thought") or "",
                "tool": tool, "args": args, "note": ev.get("note") or "",
                "obs": None, "obs_error": False,
            }
            self.blocks.append(block)
            self.step_blocks[ev.get("step")] = block
            self.thinking = (tool == "(invalid reply)")
            self.touch()
        elif typ == "observation":
            block = self.step_blocks.get(ev.get("step"))
            if block is not None:
                block["obs"] = ev.get("text") or ""
                block["obs_error"] = bool(ev.get("error"))
                tool = block.get("tool")
                args = block.get("args") or {}
                if tool in WRITE_TOOLS and not block["obs_error"] and args.get("path"):
                    self.changed_files.add(norm_rel(args["path"]))
                    self.files = list_files_under(self.root)
            self.thinking = False
            self.touch()
        elif typ == "finish":
            self.blocks.append({"kind": "final", "text": str(ev.get("summary") or "Done.")})
            self.thinking = False
            self.touch()
        elif typ in ("stopped", "max_steps", "error"):
            if typ == "error":
                level, default = "error", "Something went wrong."
            elif typ == "max_steps":
                level, default = "warn", "Step limit reached."
            else:
                level, default = "note", "Stopped."
            self.blocks.append({"kind": "notice", "level": level,
                                "text": str(ev.get("message") or default)})
            self.thinking = False
            self.touch()
        elif typ == "note":
            text = str(ev.get("text") or "")
            if text:
                self.blocks.append({"kind": "notice", "level": "note", "text": text})
                self.touch()

    def _handle_done(self, payload):
        kind = payload.get("kind")
        with self.lock:
            self.running = False
            self.thinking = False
            self.stopping = False
            self.agent = None
            if self.pending is not None:
                self.perm_result = False
                ev = self.perm_event
                self.perm_event = None
                if ev is not None:
                    ev.set()
                self.pending = None
        self._was_pending = False
        if kind == "chat":
            blk = self.chat_block
            self.chat_block = None
            if blk is not None:
                blk["done"] = True
                stopped = self.cancel_event.is_set()
                if stopped and not blk.get("error"):
                    if blk.get("text", "").strip():
                        blk["interrupted"] = True
                    else:
                        try:
                            self.blocks.remove(blk)
                        except ValueError:
                            pass
                        self.blocks.append({"kind": "notice", "level": "note", "text": "Stopped."})
                if blk.get("text", "").strip() and not blk.get("error"):
                    self.chat_pairs.append((self.chat_user_text, blk["text"]))
        else:
            self.files = list_files_under(self.root)
        self.touch()

    # ------------------------------------------------------------ keys
    def handle_key(self, key):
        if not key:
            return
        if key == "ctrl+q":
            self.quit = True
            return
        if key == "ctrl+c":
            if self.running:
                self.request_stop()
            elif self.input_chars:
                self.input_chars = []
                self.cursor = 0
                self.toast("Input cleared — press Ctrl+C again to quit.", 2.5)
                self.dirty = True
            else:
                self.quit = True
            return
        if self.pending is not None:
            self._key_permission(key)
            return
        if key == "ctrl+t":
            self.toggle_auto()
            return
        if key == "ctrl+o":
            self.expand_results = not self.expand_results
            self.toast("Tool results expanded." if self.expand_results else "Tool results collapsed.", 1.8)
            self.touch()
            return
        if self.running:
            if key in ("esc", "ctrl+x"):
                self.request_stop()
            elif key in ("pgup", "pgdn", "home", "end"):
                self._scroll_key(key)
            elif key == "ctrl+n":
                self.toast("Wait for the current task to finish, or press Esc to stop.", 2.5)
            return
        if key == "ctrl+n":
            self.new_chat()
            return
        if key == "tab":
            self.set_mode("chat" if self.mode == "code" else "code")
            return
        if key in ("pgup", "pgdn"):
            self._scroll_key(key)
            return
        if key in ("home", "end") and not self.input_chars:
            # Empty prompt: Home/End jump through the transcript; with text they edit the line.
            self._scroll_key(key)
            return
        self._key_composer(key)

    def _scroll_key(self, key):
        page = max(3, int(self.page))
        if key == "pgup":
            self.scroll = min(self.max_scroll, self.scroll + page)
        elif key == "pgdn":
            self.scroll = max(0, self.scroll - page)
        elif key == "home":
            self.scroll = self.max_scroll
        elif key == "end":
            self.scroll = 0
        self.dirty = True

    def _key_permission(self, key):
        if key in ("left", "up"):
            self.perm_choice = (self.perm_choice - 1) % 3
            self.dirty = True
        elif key in ("right", "down", "tab"):
            self.perm_choice = (self.perm_choice + 1) % 3
            self.dirty = True
        elif key == "enter":
            if self.perm_choice == 0:
                self.resolve_pending(True)
            elif self.perm_choice == 1:
                self.resolve_pending(True, always=True)
            else:
                self.resolve_pending(False)
        elif key in ("y", "Y", "1"):
            self.resolve_pending(True)
        elif key in ("a", "A", "2"):
            self.resolve_pending(True, always=True)
        elif key in ("n", "N", "3", "esc"):
            self.resolve_pending(False)
        elif key == "ctrl+x":
            self.request_stop()
        elif key in ("pgup", "pgdn", "home", "end"):
            self._scroll_key(key)

    def _key_composer(self, key):
        text = "".join(self.input_chars)
        if key == "enter":
            value = text.strip()
            if not value:
                return
            if value.startswith("/"):
                self._run_command(value)
            else:
                self.input_chars = []
                self.cursor = 0
                self.dirty = True
                if self.mode == "chat":
                    self.start_chat(value)
                else:
                    self.start_task(value)
            return
        if key == "ctrl+j":
            self._insert_composer("\n")
            return
        if key == "backspace":
            if self.cursor > 0:
                del self.input_chars[self.cursor - 1]
                self.cursor -= 1
                self.dirty = True
            return
        if key == "delete":
            if self.cursor < len(self.input_chars):
                del self.input_chars[self.cursor]
                self.dirty = True
            return
        if key == "left":
            self.cursor = max(0, self.cursor - 1)
            self.dirty = True
            return
        if key == "right":
            self.cursor = min(len(self.input_chars), self.cursor + 1)
            self.dirty = True
            return
        if key == "home":
            self.cursor = text.rfind("\n", 0, self.cursor) + 1
            self.dirty = True
            return
        if key == "end":
            nxt = text.find("\n", self.cursor)
            self.cursor = len(text) if nxt == -1 else nxt
            self.dirty = True
            return
        if key == "ctrl+u":
            start = text.rfind("\n", 0, self.cursor) + 1
            if start < self.cursor:
                del self.input_chars[start:self.cursor]
                self.cursor = start
                self.dirty = True
            return
        if key == "ctrl+k":
            end = text.find("\n", self.cursor)
            if end == -1:
                end = len(text)
            if end > self.cursor:
                del self.input_chars[self.cursor:end]
                self.dirty = True
            return
        if key == "ctrl+a":
            self.cursor = text.rfind("\n", 0, self.cursor) + 1
            self.dirty = True
            return
        if key == "ctrl+e":
            nxt = text.find("\n", self.cursor)
            self.cursor = len(text) if nxt == -1 else nxt
            self.dirty = True
            return
        if len(key) == 1 and key >= " " and key != "\x7f":
            if len(self.input_chars) < 6000:
                self._insert_composer(key)

    def _insert_composer(self, ch):
        self.input_chars[self.cursor:self.cursor] = list(ch)
        self.cursor += len(ch)
        self.dirty = True

    # ------------------------------------------------------------ slash commands
    def _run_command(self, value):
        parts = value[1:].strip().split(None, 1)
        cmd = parts[0].lower() if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""
        self.input_chars = []
        self.cursor = 0
        if cmd in ("help", "h"):
            self.blocks.append({"kind": "info", "text": HELP_TEXT})
        elif cmd in ("clear", "new", "reset"):
            self.new_chat()
            return
        elif cmd == "chat":
            if self.mode != "chat":
                self.set_mode("chat")
            if arg:
                self.start_chat(arg)
        elif cmd == "code":
            if self.mode != "code":
                self.set_mode("code")
            if arg:
                self.start_task(arg)
        elif cmd == "mode":
            want = arg.lower()
            if want in ("chat", "code"):
                self.set_mode(want)
                if want == self.mode:
                    self.toast(f"Already in {want} mode.", 2.0)
            else:
                self.blocks.append({"kind": "notice", "level": "note",
                                    "text": f"Current mode: {self.mode}. Use /mode chat or /mode code (or press Tab)."})
        elif cmd == "auto":
            want = arg.lower()
            if want in ("on", "yes", "1", "true"):
                self.set_auto(True)
            elif want in ("off", "no", "0", "false"):
                self.set_auto(False)
            elif want == "":
                self.toggle_auto()
            else:
                self.blocks.append({"kind": "notice", "level": "note", "text": "Use /auto, /auto on or /auto off."})
        elif cmd == "files":
            self.files = list_files_under(self.root)
            header = f"Files in {self.root.name or self.root}"
            if self.changed_files:
                header += "   (* changed this session)"
            if not self.files:
                text = header + "\n    (no files in this workspace)"
            else:
                lines = [("  * " if rel in self.changed_files else "    ") + rel for rel in self.files[:200]]
                if len(self.files) > 200:
                    lines.append(f"    … +{len(self.files) - 200} more files")
                text = header + "\n" + "\n".join(lines)
            self.blocks.append({"kind": "info", "text": text})
        elif cmd == "status":
            o = self.ollama
            if o is None:
                ol = "checking…"
            elif o.get("ok"):
                ol = f"ready ({self.model})"
            else:
                ol = "offline — " + str(o.get("message") or "cannot reach Ollama")
            lines = [
                "AWT CODE status",
                f"  mode          {self.mode}",
                f"  workspace     {self.root}",
                f"  model         {self.model}  via  {self.host}",
                f"  ollama        {ol}",
                f"  auto-accept   {'on' if self.auto_approve else 'off'}",
                f"  max steps     {self.max_steps}  (code mode)",
                f"  edit tests    {'allowed' if self.edit_tests else 'blocked (use --edit-tests)'}",
                f"  chat history  {len(self.chat_pairs)} exchange(s) remembered",
            ]
            self.blocks.append({"kind": "info", "text": "\n".join(lines)})
        elif cmd in ("quit", "exit", "q"):
            self.quit = True
            return
        else:
            self.toast(f"Unknown command /{cmd} — try /help", 4.0, "warn")
            self.dirty = True
            return
        self.touch()


# ---------------------------------------------------------------- terminal I/O
def write_out(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def norm_key(ch):
    if ch == "\r":
        return "enter"
    if ch == "\n":
        return "ctrl+j"
    if ch == "\t":
        return "tab"
    if ch == "\x1b":
        return "esc"
    if ch in ("\x08", "\x7f"):
        return "backspace"
    o = ord(ch)
    if o < 32:
        return "ctrl+" + chr(o + 96)
    return ch


WIN_SPECIAL = {
    "H": "up", "P": "down", "K": "left", "M": "right",
    "G": "home", "O": "end", "I": "pgup", "Q": "pgdn", "S": "delete",
}

POSIX_SEQS = [
    (b"\x1b[A", "up"), (b"\x1b[B", "down"), (b"\x1b[C", "right"), (b"\x1b[D", "left"),
    (b"\x1bOA", "up"), (b"\x1bOB", "down"), (b"\x1bOC", "right"), (b"\x1bOD", "left"),
    (b"\x1b[H", "home"), (b"\x1b[F", "end"), (b"\x1bOH", "home"), (b"\x1bOF", "end"),
    (b"\x1b[1~", "home"), (b"\x1b[4~", "end"), (b"\x1b[7~", "home"), (b"\x1b[8~", "end"),
    (b"\x1b[5~", "pgup"), (b"\x1b[6~", "pgdn"), (b"\x1b[3~", "delete"),
]


class Terminal:
    """Puts the terminal into full-screen raw mode (and restores it on exit)."""

    def __init__(self):
        self.windows = (os.name == "nt")
        self._k32 = None
        self._stdin_h = None
        self._stdout_h = None
        self._saved_in_mode = None
        self._saved_out_mode = None
        self._fd = None
        self._saved_termios = None
        self._buf = b""

    # ------------------------------------------------------------ enter / leave
    def enter(self):
        if self.windows:
            self._enter_windows()
        else:
            self._enter_posix()
        self.write("\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[2J\x1b[H")

    def leave(self):
        try:
            self.write("\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        except Exception:
            pass
        if self.windows:
            try:
                k32 = self._k32
                if k32 is not None:
                    if self._stdin_h is not None and self._saved_in_mode is not None:
                        k32.SetConsoleMode(self._stdin_h, self._saved_in_mode)
                    if self._stdout_h is not None and self._saved_out_mode is not None:
                        k32.SetConsoleMode(self._stdout_h, self._saved_out_mode)
            except Exception:
                pass
        else:
            try:
                import termios
                if self._fd is not None and self._saved_termios is not None:
                    termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved_termios)
            except Exception:
                pass

    def write(self, text):
        write_out(text)

    def _enter_windows(self):
        import ctypes
        import msvcrt
        k32 = ctypes.windll.kernel32
        k32.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k32.GetConsoleMode.restype = ctypes.c_int
        k32.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetConsoleMode.restype = ctypes.c_int
        self._k32 = k32
        try:
            self._stdin_h = ctypes.c_void_p(msvcrt.get_osfhandle(0))
            self._stdout_h = ctypes.c_void_p(msvcrt.get_osfhandle(1))
        except Exception:
            self._stdin_h = self._stdout_h = None
            return
        in_mode, out_mode = ctypes.c_uint32(), ctypes.c_uint32()
        if k32.GetConsoleMode(self._stdin_h, ctypes.byref(in_mode)):
            self._saved_in_mode = in_mode.value
            # No line input, echo, processed input (so Ctrl+C is a key) or quick-edit.
            # ENABLE_EXTENDED_FLAGS (0x0080) must be on for the quick-edit bit to apply.
            # ENABLE_MOUSE_INPUT (0x0010) + ENABLE_WINDOW_INPUT (0x0008) for scroll wheel.
            raw = (in_mode.value & ~(0x0002 | 0x0004 | 0x0001 | 0x0040)) | 0x0080 | 0x0010 | 0x0008
            k32.SetConsoleMode(self._stdin_h, ctypes.c_uint32(raw & 0xFFFFFFFF))
        if k32.GetConsoleMode(self._stdout_h, ctypes.byref(out_mode)):
            self._saved_out_mode = out_mode.value
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING | ENABLE_PROCESSED_OUTPUT, no auto-wrap.
            new_out = (out_mode.value | 0x0004 | 0x0001) & ~0x0002
            k32.SetConsoleMode(self._stdout_h, ctypes.c_uint32(new_out & 0xFFFFFFFF))

    def _enter_posix(self):
        import termios
        import tty
        self._fd = sys.stdin.fileno()
        self._saved_termios = termios.tcgetattr(self._fd)
        tty.setraw(self._fd)

    # ------------------------------------------------------------ keys
    def read_keys(self):
        if self.windows:
            return self._read_windows()
        return self._read_posix()

    def _read_windows(self):
        import ctypes
        import ctypes.wintypes as wt
        keys = []
        k32 = self._k32
        if k32 is None or self._stdin_h is None:
            return keys

        class COORD(ctypes.Structure):
            _fields_ = [("X", wt.SHORT), ("Y", wt.SHORT)]

        class KEY_EVENT_RECORD(ctypes.Structure):
            _fields_ = [
                ("bKeyDown", wt.BOOL),
                ("wRepeatCount", wt.WORD),
                ("wVirtualKeyCode", wt.WORD),
                ("wVirtualScanCode", wt.WORD),
                ("UnicodeChar", wt.WCHAR),
                ("dwControlKeyState", wt.DWORD),
            ]

        class MOUSE_EVENT_RECORD(ctypes.Structure):
            _fields_ = [
                ("dwMousePosition", COORD),
                ("dwButtonState", wt.DWORD),
                ("dwControlKeyState", wt.DWORD),
                ("dwEventFlags", wt.DWORD),
            ]

        class WINDOW_BUFFER_SIZE_RECORD(ctypes.Structure):
            _fields_ = [("dwSize", COORD)]

        class MENU_EVENT_RECORD(ctypes.Structure):
            _fields_ = [("dwCommandId", wt.UINT)]

        class FOCUS_EVENT_RECORD(ctypes.Structure):
            _fields_ = [("bSetFocus", wt.BOOL)]

        class INPUT_UNION(ctypes.Union):
            _fields_ = [
                ("KeyEvent", KEY_EVENT_RECORD),
                ("MouseEvent", MOUSE_EVENT_RECORD),
                ("WindowBufferSizeEvent", WINDOW_BUFFER_SIZE_RECORD),
                ("MenuEvent", MENU_EVENT_RECORD),
                ("FocusEvent", FOCUS_EVENT_RECORD),
            ]

        class INPUT_RECORD(ctypes.Structure):
            _fields_ = [("EventType", wt.WORD), ("Event", INPUT_UNION)]

        if not hasattr(k32, "_peek_ready"):
            k32.GetNumberOfConsoleInputEvents.argtypes = [ctypes.c_void_p, ctypes.POINTER(wt.DWORD)]
            k32.GetNumberOfConsoleInputEvents.restype = wt.BOOL
            k32.ReadConsoleInputW.restype = wt.BOOL
            k32._peek_ready = True

        n = wt.DWORD(0)
        if not k32.GetNumberOfConsoleInputEvents(self._stdin_h, ctypes.byref(n)) or n.value == 0:
            return keys

        buf = (INPUT_RECORD * min(int(n.value), 64))()
        read = wt.DWORD(0)
        if not k32.ReadConsoleInputW(self._stdin_h, ctypes.cast(buf, ctypes.POINTER(INPUT_RECORD)), len(buf), ctypes.byref(read)):
            return keys

        KEY_EVENT = 0x0001
        MOUSE_EVENT = 0x0002
        MOUSE_WHEELED = 0x0004
        for i in range(int(read.value)):
            rec = buf[i]
            if rec.EventType == KEY_EVENT:
                ev = rec.Event.KeyEvent
                if not ev.bKeyDown:
                    continue
                ch = ev.UnicodeChar
                vk = ev.wVirtualKeyCode
                # Map special keys by VK
                vk_map = {
                    0x21: "pgup", 0x22: "pgdn", 0x23: "end", 0x24: "home",
                    0x25: "left", 0x26: "up", 0x27: "right", 0x28: "down",
                    0x2D: "insert", 0x2E: "delete",
                    0x70: "f1", 0x71: "f2", 0x72: "f3", 0x73: "f4",
                }
                if vk in vk_map:
                    keys.append(vk_map[vk])
                    continue
                if vk == 0x1B:
                    keys.append("esc")
                    continue
                if vk == 0x09:
                    keys.append("tab")
                    continue
                if vk == 0x0D:
                    keys.append("enter")
                    continue
                if vk == 0x08:
                    keys.append("backspace")
                    continue
                if ch and ch not in ("\x00",):
                    keys.append(norm_key(ch))
            elif rec.EventType == MOUSE_EVENT:
                ev = rec.Event.MouseEvent
                if ev.dwEventFlags & MOUSE_WHEELED:
                    # High word of dwButtonState is signed wheel delta
                    delta = ctypes.c_short((ev.dwButtonState >> 16) & 0xFFFF).value
                    if delta > 0:
                        keys.append("pgup")
                    elif delta < 0:
                        keys.append("pgdn")
        return keys

    def _read_posix(self):
        import select
        keys = []
        if self._fd is None:
            return keys
        try:
            ready, _, _ = select.select([self._fd], [], [], 0)
        except Exception:
            return keys
        if not ready:
            return keys
        try:
            data = os.read(self._fd, 1024)
        except OSError:
            return keys
        if not data:
            return ["ctrl+q"]
        self._buf += data
        while self._buf and len(keys) < 64:
            b = self._buf
            if b[0] == 0x1B:
                matched = None
                for seq, name in POSIX_SEQS:
                    if b.startswith(seq):
                        matched = (len(seq), name)
                        break
                if matched:
                    self._buf = b[matched[0]:]
                    keys.append(matched[1])
                    continue
                if len(b) == 1:
                    self._buf = b""
                    keys.append("esc")
                    continue
                if b[1:2] in (b"[", b"O"):
                    consumed = None
                    for j in range(2, len(b)):
                        if 0x40 <= b[j] <= 0x7E:
                            consumed = j + 1
                            break
                    if consumed is None:
                        if len(b) < 16:
                            break
                        consumed = len(b)
                    self._buf = b[consumed:]
                    continue
                # Alt+key: drop the Alt prefix and handle the key normally.
                self._buf = b[1:]
                continue
            if b[0] < 0x80:
                ch = chr(b[0])
                self._buf = b[1:]
                keys.append(norm_key(ch))
                continue
            first = b[0]
            need = 2 if first < 0xE0 else (3 if first < 0xF0 else 4)
            if len(b) < need:
                break
            try:
                ch = b[:need].decode("utf-8")
            except Exception:
                ch = ""
                need = 1
            self._buf = b[need:]
            if ch:
                keys.append(ch)
        return keys


# ---------------------------------------------------------------- main loop
def run_tui(app):
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    term = Terminal()
    last_draw = 0.0
    try:
        term.enter()
        size = shutil.get_terminal_size((120, 34))
        app.last_w, app.last_h = size.columns, size.lines
        cv = render_frame(app, size.columns, size.lines)
        term.write(cv.to_ansi())
        app.dirty = False
        last_draw = time.monotonic()
        while not app.quit:
            size = shutil.get_terminal_size((120, 34))
            w, h = size.columns, size.lines
            size_changed = (w != app.last_w or h != app.last_h)
            app.last_w, app.last_h = w, h
            try:
                keys = term.read_keys()
            except KeyboardInterrupt:
                break
            for key in keys:
                app.handle_key(key)
                if app.quit:
                    break
            if app.quit:
                break
            app.drain_queue()
            now = time.monotonic()
            with app.lock:
                running = app.running
            toast_active = bool(app.toast_msg and now < app.toast_until)
            if app.toast_msg and now >= app.toast_until:
                app.toast_msg = None
                app.dirty = True
            animating = running or toast_active
            need_redraw = (app.dirty or size_changed or (animating and (now - last_draw) >= 0.07))
            if need_redraw:
                cv = render_frame(app, w, h, now)
                term.write(cv.to_ansi())
                app.dirty = False
                last_draw = time.monotonic()
            if not keys:
                time.sleep(0.02)
    except (KeyboardInterrupt, BrokenPipeError, OSError):
        pass
    finally:
        app.shutdown()
        term.leave()


def main():
    parser = argparse.ArgumentParser(
        description="AWT CODE: a terminal chat + coding agent using Ollama."
    )
    parser.add_argument("--dir", default=".", help="workspace/project folder (default: current folder)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default: {DEFAULT_MODEL})")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Ollama URL (default: {DEFAULT_HOST})")
    parser.add_argument("--mode", choices=["code", "chat"], default="chat",
                        help="start in code or chat mode (default: code)")
    parser.add_argument("--max-steps", type=int, default=12, help="max agent steps per task (default 12)")
    parser.add_argument("--temperature", type=float, default=0.2, help="model randomness in code mode (default 0.2)")
    parser.add_argument("--chat-temperature", type=float, default=0.5, help="model randomness in chat mode (default 0.5)")
    parser.add_argument("--num-ctx", type=int, default=4096, help="context size in tokens (default 4096)")
    parser.add_argument("--yes", action="store_true", help="start with auto-accept switched on (careful!)")
    parser.add_argument("--edit-tests", action="store_true", help="allow AWT CODE to edit test files (off by default)")
    args = parser.parse_args()

    root = Path(args.dir).resolve()
    if not root.is_dir():
        print(f"Workspace folder does not exist: {root}")
        sys.exit(1)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("AWT CODE needs an interactive terminal window (Windows Terminal or PowerShell).")
        print("For a plain scrolling version, run minicode.py instead:")
        print("  .\\.venv\\Scripts\\python.exe minicode.py --dir agent_tests\\demo_project")
        sys.exit(1)

    app = TuiApp(
        root=root, model=args.model, host=args.host, auto_approve=args.yes,
        max_steps=args.max_steps, temperature=args.temperature, num_ctx=args.num_ctx,
        edit_tests=args.edit_tests, mode=args.mode, chat_temperature=args.chat_temperature,
    )
    try:
        run_tui(app)
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
