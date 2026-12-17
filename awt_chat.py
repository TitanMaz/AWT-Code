# smart_chat.py -- The genuinely smart local assistant on your laptop.
#
# MiniChat (chat_with_minichat.py) is our from-scratch toy: 4.8 million knobs
# trained in ~20 minutes on children's stories and scripted chats. It is great
# for learning how LLMs work, but it cannot really understand the world or
# write code.
#
# SmartChat uses a real, pretrained open-weight model that is ALREADY on your
# computer: qwen2.5-coder:3b, served by Ollama. It is still 100% local, private
# and free. The Python program adds what a raw model lacks:
#
#   1. Multi-turn conversation with streaming replies
#   2. A persistent memory notebook (data/smart_memory.json): tell it your
#      name, favorite things, where you live, or "remember that ..." and it
#      recalls them in future sessions too.
#   3. An exact calculator tool for arithmetic (calculator.py)
#   4. A clear system prompt: honest, friendly, writes real code.
#
# Run:
#   .\.venv\Scripts\python.exe smart_chat.py
#   .\.venv\Scripts\python.exe smart_chat.py --temperature 0.4
#
# Commands inside chat: /help, /memory, /forget [key], /clear, /temp 0.5, /quit
# Needs: Ollama running with qwen2.5-coder:3b (you already have it).
# If Ollama is not running, open the Ollama app or run:  ollama serve

import argparse
import datetime as _dt
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

from calculator import arithmetic_reply

HERE = Path(__file__).resolve().parent
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("SMART_MODEL", "qwen2.5-coder:3b")
DEFAULT_MEMORY = HERE / "data" / "smart_memory.json"

# Words that should not be mistaken for a name in "i am ..." sentences.
NOT_A_NAME = {
    "sad", "happy", "tired", "hungry", "bored", "fine", "good", "great", "ok",
    "okay", "sorry", "back", "here", "ready", "confused", "angry", "scared",
    "sick", "busy", "done", "a", "an", "the", "not", "so", "very", "feeling",
    "cold", "hot", "sleepy", "excited", "proud", "lonely", "nervous", "calm",
    "well", "bad", "better", "best", "old", "young", "new", "just", "still",
    "learning", "working", "trying", "going", "from", "in", "at", "on",
}
CUT = re.compile(
    r"\b(?:and|but|please|thanks|thank|what|whats|who|where|how|when|why)\b"
)


# ---------------------------------------------------------------- memory
def load_memory(path):
    path = Path(path)
    if not path.exists():
        return {"facts": {}, "notes": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"facts": {}, "notes": []}
    if not isinstance(data, dict):
        return {"facts": {}, "notes": []}
    data.setdefault("facts", {})
    data.setdefault("notes", [])
    return data


def save_memory(path, memory):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(memory, indent=2, ensure_ascii=False), encoding="utf-8")


def _phrase(text, max_words):
    text = CUT.split(text)[0].strip(" .,!?:;")
    words = [w for w in text.split() if w][:max_words]
    return " ".join(words)


def extract_memory_updates(text):
    """Spot simple personal facts in a user message.

    Returns (facts_dict, notes_list). facts keys look like 'name',
    'favorite color', 'location', 'age'.
    """
    raw = text.strip()
    low = raw.lower().replace("\u2019", "'")
    low = re.sub(r"\s+", " ", low).strip()
    explicit = re.match(r"^(?:please\s+)?remember\s+(?:that\s+|this\s*:?\s*)?(.+)$", low)
    core = explicit.group(1).strip() if explicit else low
    core = re.sub(r"^(?:please\s+)?remember\s+(?:that\s+)?", "", core).strip()

    facts = {}
    notes = []

    # favorite X is Y
    m = re.search(r"\bmy favou?rite ([a-z][a-z ]{0,28}?) is (.+)$", core)
    if m:
        thing = re.sub(r"\s+", " ", m.group(1)).strip()
        value = _phrase(m.group(2), 5)
        if thing and value:
            facts["favorite " + thing.replace("colour", "color")] = value

    # age
    m = re.search(r"\bmy age is (\d{1,3})\b", core) or re.search(
        r"\b(?:i am|im) (\d{1,3})\s*(?:years? old|yo)\b", core
    )
    if m and "age" not in facts:
        facts["age"] = m.group(1)

    # name
    if not facts:
        m = re.search(r"\b(?:my name is|you can call me|call me)\s+(.+)$", core)
        if m:
            name = _phrase(m.group(1), 2)
            if name:
                facts["name"] = name.title() if name.islower() else name
        else:
            m = re.fullmatch(r"(?:i am|im) ([a-z][a-z\-]{1,20})", core)
            if m and m.group(1) not in NOT_A_NAME:
                facts["name"] = m.group(1).title()

    # location
    if not facts:
        m = re.search(r"\b(?:i live in|i am from|im from|i come from)\s+(.+)$", core)
        if m:
            place = _phrase(m.group(1), 4)
            if place:
                facts["location"] = place.title()

    # Explicit "remember that ..." with no structured fact becomes a note.
    if not facts and explicit:
        note = raw[raw.lower().find(core[:min(12, len(core))]):].strip(" .!") if core else ""
        if not note:
            note = explicit.group(1).strip(" .!")
        if note:
            notes.append(note[:200])
    return facts, notes


def apply_memory_updates(memory, facts, notes):
    changed = []
    for key, value in facts.items():
        if memory["facts"].get(key) != value:
            memory["facts"][key] = value
            changed.append(f"{key}: {value}")
    for note in notes:
        if note not in memory["notes"]:
            memory["notes"].append(note)
            changed.append(f"note: {note}")
    return changed


def memory_prompt(memory):
    lines = []
    for key, value in memory.get("facts", {}).items():
        lines.append(f"- {key.capitalize()}: {value}")
    for note in memory.get("notes", []):
        lines.append(f"- Note: {note}")
    if not lines:
        return "You do not have any saved facts about the user yet."
    return "Saved facts about the user (use them naturally when relevant):\n" + "\n".join(lines)


# ---------------------------------------------------------------- Ollama
def system_prompt(model, memory):
    today = _dt.date.today().strftime("%A, %B %d, %Y")
    return (
        "You are SmartChat, a helpful, friendly and honest AI assistant running "
        f"locally on the user's laptop (model: {model}). Today is {today}.\n\n"
        "You can hold real conversations, explain ideas simply, write and fix code, "
        "and help with everyday questions. Be warm and clear. For code, use markdown "
        "code blocks with the language name. If you are unsure or do not know "
        "something, say so honestly instead of making things up. Do not pretend to "
        "have done things you did not do.\n\n"
        "The program around you automatically handles simple arithmetic and saves "
        "personal facts in a memory notebook.\n\n"
        + memory_prompt(memory)
    )


def ollama_error_text(exc, host, model):
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read().decode("utf-8", errors="replace")
            data = json.loads(body)
            msg = data.get("error", body)
        except Exception:
            msg = str(exc)
        if "not found" in str(msg).lower():
            return f"Ollama does not have the model '{model}'. Run: ollama pull {model}"
        return f"Ollama error: {msg}"
    if isinstance(exc, urllib.error.URLError) or isinstance(exc, ConnectionError):
        return (
            f"Cannot reach Ollama at {host}. Make sure Ollama is running "
            "(open the Ollama app or run 'ollama serve' in another terminal)."
        )
    return f"Ollama problem: {exc}"


def check_ollama(host, model):
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"! {ollama_error_text(exc, host, model)}")
        return False
    names = [m.get("name", "") for m in data.get("models", [])]
    if model not in names and model + ":latest" not in names:
        print(f"! Model '{model}' is not installed in Ollama.")
        print(f"  Installed models: {', '.join(names) if names else '(none)'}")
        print(f"  Run: ollama pull {model}")
        return False
    return True


def stream_chat(host, payload):
    """Send a chat request to Ollama and print the reply as it streams."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    parts = []
    shown_any = False
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "error" in obj:
                    raise RuntimeError(obj["error"])
                piece = obj.get("message", {}).get("content", "")
                if piece:
                    print(piece, end="", flush=True)
                    parts.append(piece)
                    shown_any = True
                if obj.get("done"):
                    break
    except Exception as exc:
        if shown_any:
            print()
        text = ollama_error_text(exc, host, payload.get("model", "?"))
        print(text)
        return None
    print()
    return "".join(parts)


# ---------------------------------------------------------------- main
HELP_TEXT = """Commands:
  /help              show this help
  /memory            show what SmartChat remembers about you
  /forget            clear the whole memory notebook
  /forget <key>      forget one fact, e.g. /forget favorite color or /forget note
  /clear             start a new conversation (memory is kept)
  /temp 0.5          change randomness (0 = focused, 1 = creative; default 0.7)
  /quit              exit

Examples to try:
  my name is Ali
  what is 1234 * 5678?
  explain how a for loop works, with an example
  write a python function that checks if a word is a palindrome
  remember that I am learning Python
  what do you remember about me?"""


def show_memory(memory):
    facts = memory.get("facts", {})
    notes = memory.get("notes", [])
    if not facts and not notes:
        print("(Memory notebook is empty. Try: my name is Ali)\n")
        return
    print("Memory notebook:")
    for key, value in facts.items():
        print(f"  - {key}: {value}")
    for i, note in enumerate(notes, 1):
        print(f"  - note {i}: {note}")
    print()


def main():
    parser = argparse.ArgumentParser(description="SmartChat: local assistant powered by Ollama.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Ollama server URL (default: {DEFAULT_HOST})")
    parser.add_argument("--temperature", type=float, default=0.7, help="0 = focused, 1 = creative (default 0.7)")
    parser.add_argument("--num-ctx", type=int, default=4096, help="context size in tokens (default 4096)")
    parser.add_argument("--max-tokens", type=int, default=900, help="max reply length in tokens (default 900)")
    parser.add_argument("--memory", default=str(DEFAULT_MEMORY), help="path to memory JSON file")
    args = parser.parse_args()

    host = args.host.rstrip("/")
    print("SmartChat -- your local AI assistant (via Ollama)")
    print(f"Model: {args.model} | 100% local and private | temperature {args.temperature}")
    print("Commands: /help, /memory, /forget, /clear, /temp 0.5, /quit\n")

    if not check_ollama(host, args.model):
        sys.exit(1)

    memory_path = Path(args.memory)
    memory = load_memory(memory_path)
    history = []  # list of {"role": ..., "content": ...}

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user:
            continue

        cmd = user.lower()
        if cmd in {"/quit", "/exit", "quit", "exit"}:
            print("SmartChat: Bye! Come back soon.\n")
            break
        if cmd in {"/help", "help"}:
            print(HELP_TEXT + "\n")
            continue
        if cmd in {"/clear", "/reset", "clear", "reset"}:
            history = []
            print("(New conversation started. Your saved memory is still there.)\n")
            continue
        if cmd == "/memory":
            show_memory(memory)
            continue
        if cmd.startswith("/forget"):
            parts = user.split(maxsplit=1)
            if len(parts) == 1:
                memory = {"facts": {}, "notes": []}
                save_memory(memory_path, memory)
                print("(Memory notebook cleared.)\n")
            else:
                key = parts[1].strip().lower()
                removed = False
                for k in list(memory["facts"]):
                    if k.lower() == key:
                        del memory["facts"][k]
                        removed = True
                if key == "note":
                    removed = bool(memory["notes"])
                    memory["notes"] = []
                elif key.startswith("note "):
                    try:
                        idx = int(key.split()[1]) - 1
                        memory["notes"].pop(idx)
                        removed = True
                    except Exception:
                        pass
                save_memory(memory_path, memory)
                print("(Forgot that.)\n" if removed else "(I did not have that in memory.)\n")
            continue
        if cmd.startswith("/temp"):
            parts = user.split()
            try:
                args.temperature = float(parts[1])
                print(f"(temperature is now {args.temperature})\n")
            except (IndexError, ValueError):
                print("(usage: /temp 0.5)\n")
            continue

        # 1) Save any personal facts from this message before replying.
        facts, notes = extract_memory_updates(user)
        changed = apply_memory_updates(memory, facts, notes)
        if changed:
            save_memory(memory_path, memory)

        # 2) Exact arithmetic tool.
        calc = arithmetic_reply(user)
        if calc is not None:
            print(f"SmartChat: {calc}\n")
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": calc})
            continue

        # 3) Talk to the local model with history + latest memory.
        history.append({"role": "user", "content": user})
        messages = [{"role": "system", "content": system_prompt(args.model, memory)}] + history
        payload = {
            "model": args.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": args.temperature,
                "num_ctx": args.num_ctx,
                "num_predict": args.max_tokens,
            },
        }
        print("SmartChat: ", end="", flush=True)
        reply = stream_chat(host, payload)
        if reply is None:
            history.pop()  # drop the failed user message so history stays consistent
            print()
            continue
        history.append({"role": "assistant", "content": reply})
        print()

        # 4) Keep history safely inside the context window (roughly 4 chars/token).
        budget = max(3000, args.num_ctx * 3)
        while len(history) > 2 and sum(len(m["content"]) for m in history) > budget:
            history.pop(0)
            history.pop(0)


if __name__ == "__main__":
    main()
