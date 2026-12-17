# ai-journey — build an AI from one neuron to a mini-ChatGPT

You asked for a language model that competes with ChatGPT, and to learn how it
works along the way. This folder is that journey: every lesson builds a real
piece of AI on your own laptop.

## The honest answer first

A true ChatGPT competitor cannot be built on one laptop. ChatGPT-class models
are trained by large teams on thousands of GPUs, with trillions of words and
months of tuning. What we **can** build is a real language model with the same
core ideas, small enough to train in minutes on your RTX 3050 Ti.

That's what is in this folder now — **two chat assistants and a terminal app**:

- **MiniChat v3** (`chat_with_minichat.py`) — built **from scratch** on your
  laptop. MiniGPT v2 (4.84M parameters, 18M characters of stories) fine-tuned
  on **27,500 richer multi-turn conversations** (94,854 user turns). It knows
  simple world/coding facts, answers honestly about its limits, handles
  3-step follow-ups, and plugs into a memory notebook (7 personal facts) and
  an exact calculator tool. It is still a tiny model — a great toy car built
  with the same engine design as a real one.
- **SmartChat** (`awt_chat.py`) — the **genuinely smart** local assistant.
  It uses a real pretrained open-weight model that is already on your laptop
  (`qwen2.5-coder:3b`, served by Ollama) plus streaming chat, a persistent
  memory notebook, and an exact calculator tool. It can explain things, hold
  a real conversation and **write real code** — still 100% local, private and
  free. This is the one to use for real questions.
- **AWT CODE** (`awt_code.py`) — a clean full-screen app that lives
  **inside your terminal** (no browser, standard library only). It is both
  things in one window: **chat mode** for everyday questions with streaming
  replies, and **code mode** where the MiniCode agent reads, edits and tests
  files in a project folder — asking permission before every change.

None of these beats ChatGPT — frontier models are far bigger — but AWT CODE
and SmartChat are genuinely useful, and MiniChat shows you exactly
what is happening under the hood.

## Lessons completed

| # | Lesson | Files | What you learn | Result |
|---|--------|-------|----------------|--------|
| 1 | One neuron | `lesson1.py` | Weights, bias, loss, gradient descent | Learns pass/fail from study hours |
| 2 | Digit recognizer | `lesson2.py` | Layers, PyTorch, GPU, backprop | 97.42% on handwritten digits |
| 3 | MiniGPT v1 | `minigpt.py`, `lesson3.py` | Tokens, embeddings, attention, next-token prediction | Val loss 4.13 → 0.686 in ~5.5 min |
| 4 | MiniChat v1 (single-turn) | `chat_data.py`, `lesson4.py` | Pre-training vs. fine-tuning | Chat val loss 2.61 → 0.125 in ~3.5 min |
| 5 | MiniGPT v2 (bigger, longer memory) | `lesson5.py` | Scaling layers, width, context and data | Val loss 4.33 → **0.598** in ~12 min |
| 6 | MiniChat v2 (multi-turn) | `multi_chat_data.py`, `multichat.py`, `lesson6.py` | Conversation history, memory, follow-ups, repetition guard | Chat val loss 2.04 → **0.098** in ~6.5 min |
| 7 | MiniChat v3 + SmartChat (smarter) | `multi_chat_data_v3.py`, `calculator.py`, `lesson7.py`, `awt_chat.py` | Tools around a model (memory notebook, calculator), richer instruction data, local pretrained LLM via Ollama | Chat val loss 2.03 → **0.105** in ~8 min; `test_minichat.py` **31/31**; SmartChat writes real code |
| 8 | MiniCode + AWT CODE (a tiny coding agent + terminal app) | `awt_agent.py`, `awt_code.py`, `agent_tests/demo_project/` | The agent loop: model picks a tool → Python runs it → result goes back to the model → repeat until done; one terminal app for chat and coding with permission prompts | Fixed a real bug in the demo project (ran tests → read file → edited code → tests passed) in 6 steps; AWT CODE drives the same loop live |

Files and checkpoints:

- `awt_chat.py` — **SmartChat**, the smart local assistant (Ollama + `qwen2.5-coder:3b`), with streaming, persistent memory and calculator.
- `awt_agent.py` — **MiniCode**, a tiny local coding agent (the engine behind AWT CODE's code mode): works inside a project folder with tools to list/read/search files, write/append/edit files, run commands, and finish. Asks permission before edits/commands. Also runs on its own as a plain scrolling terminal version.
- `awt_code.py` — **AWT CODE**: the full-screen terminal app (no browser, no web server, standard library only). One window, two modes: **chat mode** (streaming conversation with Ollama) and **code mode** (the MiniCode agent). Press Tab to switch. Dark grey interface with a blue accent, animated spinner line, clean tool lines (`▸ Read(file)`, `▸ Bash(command)`), collapsible results and a small permission box before edits and commands.
- `agent_tests/demo_project/` — small practice project for MiniCode with one deliberate bug in `math_utils.py`.
- `chat_with_minichat.py` — **MiniChat v3** from-scratch chat; uses `minichat3.pt` (falls back to `minichat2.pt`).
- `multichat.py` — conversation engine: history, 7-fact memory notebook, calculator tool, repetition guard, response trimming.
- `calculator.py` — small safe arithmetic tool (any size numbers) used by both assistants.
- `test_minichat.py` — automatic health check for MiniChat.
- `talk_to_minigpt.py` — story writing; uses `minigpt2.pt` automatically if present, else v1.
- `minigpt2.pt` — MiniGPT v2 story model (4.84M knobs, 384-char context).
- `minichat3.pt` — current MiniChat checkpoint (built from `minigpt2.pt`).
- `minichat2.pt` — MiniChat v2 checkpoint (kept as backup/fallback).
- `minigpt.pt` / `minichat.pt` — v1 models still work with `lesson3.py`/`lesson4.py`.
- `data/` — training text for the lessons (TinyStories sample, generated chat conversations). `data/smart_memory.json` is SmartChat's personal memory notebook: it is created automatically when you tell it something and is not committed. `data/MNIST/` is downloaded automatically by `lesson2.py` and is not committed either.
- `MATHMATE_PLAN.md` — the original step-by-step math helper plan, preserved.

## Try it

```powershell
cd C:\Users\super\ai-journey

# 1) THE SMART ONE: real conversation, real explanations, real code (needs Ollama running)
.\.venv\Scripts\python.exe awt_chat.py
#   Try:
#     my name is Ali
#     what is my name?
#     explain gravity in two simple sentences
#     write a python function to check if a word is a palindrome
#     what is 1234 * 5678?
#     remember that I am learning Python
#     /memory   (show saved facts)   /forget   /clear   /help   /quit

# 2) THE FROM-SCRATCH TOY: MiniChat v3 (4.84M knobs, memory notebook + calculator)
.\.venv\Scripts\python.exe chat_with_minichat.py
#   Try:
#     my name is ali
#     my favorite animal is red panda
#     my hobby is drawing
#     whats my name?
#     what is my favorite animal?
#     whats your favourite colour
#     who made you?
#     can you write code?
#     what is the capital of canada?
#     what is python?
#     what is 1234 * 5678?
#     tell me about space   ->   tell me more   ->   tell me more
#     tell me a joke        ->   tell me another joke
#     tell me a story       ->   tell me another story
#     bye
#   Commands: /clear, /temp 0.4, /help, /quit

# 3) THE TERMINAL APP: AWT CODE -- a chatbot and coding AI in one window, no browser
#    (full-screen terminal UI; standard library only; needs Ollama running)
.\.venv\Scripts\python.exe awt_code.py --dir agent_tests\demo_project
#    Two modes in the same window -- press Tab (or type /chat, /code) to switch:
#      chat mode  ask anything; replies stream in live and it remembers the conversation
#      code mode  describe a task; AWT CODE reads, edits and runs things in the workspace
#    Type a message and press Enter. In code mode try the demo project task:
#      Run the tests in test_math_utils.py, find the bug, fix it in math_utils.py, and run the tests again.
#    Before any file edit or command a small box asks what to do:
#      1. Yes     2. Yes, and don't ask again this session     3. No
#      Answer with arrows + Enter, or Y = yes / A = don't ask again / N = no.
#    Keys: Enter send, Ctrl+J new line, Tab chat/code mode, Esc or Ctrl+X stop the current reply or task,
#      Ctrl+T auto-accept, Ctrl+O expand/collapse tool results, PgUp/PgDn scroll (Home/End jump when
#      the input is empty), Ctrl+N new conversation, Ctrl+C stop or clear input (again to quit), Ctrl+Q quit.
#    Slash commands: /help /clear /chat [msg] /code [task] /mode [chat|code] /auto [on|off] /files /status /quit
#    Start in chat mode:  add --mode chat
#    Options: --dir <folder>, --mode chat|code, --model, --host, --max-steps 12, --temperature,
#             --chat-temperature, --num-ctx, --yes, --edit-tests   (window must be at least 64 x 18)
#    Plain scrolling version -- interactive mode on the demo project (it has one deliberate bug):
.\.venv\Scripts\python.exe awt_agent.py --dir agent_tests\demo_project
#    Then type a task, for example:
#      Run the tests in test_math_utils.py, find the bug, fix it in math_utils.py, and run the tests again.
#    It asks you to approve (y/N) each file edit and command.
#    One-shot task, auto-approve edits and commands (careful!):
.\.venv\Scripts\python.exe awt_agent.py --dir agent_tests\demo_project --yes -p "Run the tests in test_math_utils.py, find the bug, fix it in math_utils.py, and run the tests again to confirm they pass."
#    Use it on ANY project folder: cd into that folder and run
#      C:\Users\super\ai-journey\.venv\Scripts\python.exe C:\Users\super\ai-journey\awt_agent.py
#    Options: --dir <folder>, -p "<task>", --yes, --max-steps 12, --model qwen2.5-coder:3b, --edit-tests, --verbose
#    (Restore the demo bug any time: change "return a + b" back to "return a - b" in agent_tests\demo_project\math_utils.py.)

# Write stories with the story model
.\.venv\Scripts\python.exe talk_to_minigpt.py "Once upon a time"

# Check MiniChat automatically (memory, calculator, knowledge, follow-ups, math)
.\.venv\Scripts\python.exe test_minichat.py

# Re-run the lessons from scratch
.\.venv\Scripts\python.exe lesson5.py             # ~12 min -> minigpt2.pt
.\.venv\Scripts\python.exe multi_chat_data_v3.py   # seconds -> data/multi_chat_v3_*.txt
.\.venv\Scripts\python.exe lesson7.py             # ~8 min (needs minigpt2.pt) -> minichat3.pt
# Older v2 path:
.\.venv\Scripts\python.exe multi_chat_data.py      # seconds -> data/multi_chat_*.txt
.\.venv\Scripts\python.exe lesson6.py             # ~6.5 min -> minichat2.pt
# Older v1 path:
.\.venv\Scripts\python.exe lesson3.py             # ~5.5 min -> minigpt.pt
.\.venv\Scripts\python.exe lesson4.py             # ~3.5 min -> minichat.pt
```

If SmartChat says it cannot reach Ollama, open the Ollama app or run
`ollama serve` in another PowerShell window. If the model is missing, run
`ollama pull qwen2.5-coder:3b`.

## How an LLM works, in six simple steps

1. **Tokens** — Computers only understand numbers. We give every character
   (or word-piece) an ID number.
2. **Embeddings** — Each token becomes a list of numbers describing its
   "meaning", learned during training.
3. **Attention** — Every token looks back at earlier tokens to decide which
   ones matter for what comes next. "The cat sat on the ___" should pay
   attention to "cat" and "sat".
4. **MLP** — A small neural network applied to each token; most knowledge is
   stored here.
5. **Stack blocks** — Attention + MLP repeated several times. MiniGPT v2 has 6
   blocks (v1 had 4); GPT-class models have dozens to hundreds.
6. **Predict the next token** — Compare the prediction with the real next
   character, measure surprise (loss), and nudge every knob a tiny bit
   (backpropagation). Repeat millions of times.

**Pre-training** (Lessons 3 & 5) teaches language by reading lots of text.
**Fine-tuning** (Lessons 4, 6 & 7) teaches behaviour: see a `User:` message, write
an `Assistant:` reply. ChatGPT uses the same two stages, plus much more.

### How MiniChat holds a conversation (in simple terms)

A plain language model has no memory — it only sees the text you hand it right
now. So the chat engine (`multichat.py`) hands it the recent transcript every
time:

```
User: my name is alex
Assistant: Nice to meet you, Alex! How can I help you today?

User: what is my name?
Assistant:
```

The model continues the transcript, the engine cuts the reply at the first
newline, saves it in the history, and repeats. Because the transcript is inside
the model's 384-character window, the model can "see" what you said earlier —
that's how it recalls your name. When the conversation gets too long, the
oldest question+answer pairs are dropped whole, so nothing gets cut in half.

For "tell me another story/joke" the greedy (always-pick-the-best-guess) model
tended to repeat the same reply. `ChatEngine.reply` now checks whether the new
reply is already in the history and, if so, retries with a little randomness
(like rolling the dice a few times until a fresh answer comes out).

**Memory notebook:** the neural net only knew the names it practiced (`Ali`
came out as `Alex`, `Bob` as `Bobo`), so the chat program keeps a tiny notebook
for **name, favorite color, age, city, favorite animal, favorite food and
hobby** — like a real assistant using a memory tool. When you tell it a fact,
it writes it down and replies correctly; when you ask about it later, it reads
the fact back, even for names it never saw and even after the fact scrolls out
of the 384-character window. If you never told it a fact, it says so instead of
guessing. Everything else still comes from the model.

**Calculator tool (`calculator.py`):** a small model can't really add
`1234 * 5678`, so the chat program spots arithmetic in your message, checks it
safely with Python, and answers exactly. It works for any size numbers,
parentheses, word forms ("add 12 and 9", "subtract 7 from 20"), and dividing by
zero. The same tool is used by SmartChat.

### SmartChat: why a real local model is smarter

MiniChat is a toy built from scratch in ~20 minutes. SmartChat (`awt_chat.py`)
instead talks to **qwen2.5-coder:3b**, a real pretrained open-weight model that
already sits on this laptop in Ollama (about 2 GB). It was trained by others on
a huge amount of text, so it actually understands language, explains ideas and
writes working code. SmartChat adds what makes an assistant feel personal:

- **Streaming multi-turn chat** — replies appear word by word and it remembers
  the conversation (the last few exchanges stay in its context window).
- **Persistent memory notebook** (`data/smart_memory.json`) — say "my name is
  Ali", "my favorite color is blue", "I live in Sydney", or "remember that I
  am learning Python", and it saves them and recalls them in later sessions too.
- **Exact calculator** — arithmetic questions are solved by Python, not guessed.
- **Honest system prompt** — tells it to be clear, admit when it does not know,
  and give real code with markdown blocks.

It is still 100% local, private and free. It will not beat ChatGPT, but it can
genuinely help you with real questions, explanations and code.

### MiniCode: how a coding agent works (in simple terms)

Tools like Claude Code and OpenCode are not a different kind of AI — they are a
**loop around a model** plus tools. MiniCode (`awt_agent.py`) is the same idea in
about 800 lines of Python:

1. You give a coding task in plain English.
2. The model replies with **one JSON action**: a short `thought`, a `tool` name,
   and `args` (Ollama's structured output forces valid JSON, which even the 3B
   model can follow).
3. MiniCode runs that tool in your project folder:
   `list_files`, `read_file`, `search_files`, `write_file`, `append_file` (add
   new code to the end of a file), `edit_file` (exact text replace),
   `run_command` (PowerShell), or `finish`.
4. The tool result (file contents, command output, error) is sent back to the
   model as an observation, and it chooses the next step. Repeat until `finish`
   or `--max-steps`.

Safety and "guard rails" that make a small model usable:

- **Permission prompts:** every file write/append/edit and every command asks
  for permission — `y/N` in the plain terminal, or the rounded permission box in
  the terminal app (`awt_code.py`) — unless you pass `--yes`, pick "don't
  ask again", or flip auto-accept.
- **Workspace sandbox:** paths are resolved inside the project folder only.
- **Read before edit:** the agent must `read_file` a file before editing it.
- **Tests are protected:** `test_*.py` / `*_test.py` cannot be edited unless
  you pass `--edit-tests`, so the agent can't "cheat" by changing the tests.
- **Forgiving edits:** if the model slightly mis-copies text (quote style or a
  skipped docstring line), `edit_file` matches the first/last real lines and
  replaces that block, then you verify by re-reading or running tests.
- **Loop breaker:** repeating the same failing call is blocked with a nudge.

What was tested on the demo project: MiniCode ran `python test_math_utils.py`,
saw `FAIL: add 2 and 3`, read `math_utils.py`, changed `return a - b` to
`return a + b`, ran the tests again, and finished with all tests passing — in
6 steps. It also read a file to summarize it, added a new `subtract(a, b)`
function with `append_file` (and fixed the failing test), created a new file,
and asked for permission in interactive mode.

**AWT CODE (`awt_code.py`)** — how it works, briefly:

- One full-screen terminal app: no browser and no local web server, standard
  library only. It draws a quiet dark grey interface with a blue accent on the
  terminal's alternate screen and restores your window when you quit. Built for
  Windows Terminal / PowerShell (plus best-effort ANSI/termios support on
  Linux/macOS). The window needs to be at least 64 x 18.
- **Two modes, one window.** *Code mode* wraps `MiniCodeAgent` from
  `awt_agent.py`; *chat mode* streams replies straight from Ollama's `/api/chat`
  endpoint and keeps the last few exchanges as conversation history. Tab
  switches between them; `/chat [message]` and `/code [task]` switch and send
  in one go.
- **Layout.** A welcome banner at the top (workspace, model, Ollama status),
  then a flat transcript: your message as `> ...`, the model's short thought in
  dim text, tool calls as `▸ Read(file)` / `▸ Bash(command)` / `▸ Edit(file)`,
  and each result as a `⎿` preview (3 lines; Ctrl+O expands everything).
  Replies end with the blue `◆` bullet and light markdown (code blocks, bold,
  inline code). While work is happening a blue spinner line
  (`Thinking… (esc to interrupt · 3s)`) ticks at the bottom. The prompt sits
  between two thin rules with a status line underneath: shortcuts on the left,
  `auto-accept off · code mode` on the right.
- **Permission box.** The agent thread waits; a small rounded box appears just
  above the prompt with the action (for example "Edit file math_utils.py" with
  the removed line in red and the added line in green), then `1. Yes`,
  `2. Yes, and don't ask again this session` (turns auto-accept on), `3. No`.
  Arrows + Enter or Y / A / N answer it; Esc denies; Ctrl+X denies and stops
  the task.
- **Keys and commands.** Enter sends, Ctrl+J makes a new line; Backspace,
  Delete, arrows, Home/End edit the text. PgUp/PgDn scroll the transcript
  (Home/End jump to top/bottom when the input is empty). Esc or Ctrl+X stops
  a running reply or task; Ctrl+C stops, then clears the input, then quits on
  the next press. Ctrl+T toggles auto-accept, Ctrl+N starts a new
  conversation, Ctrl+Q quits. Slash commands: `/help`, `/clear`, `/chat`,
  `/code`, `/mode`, `/auto`, `/files`, `/status`, `/quit`.
- **Testable by design.** UI state (`TuiApp`) is separate from the terminal and
  drawing is a pure `render_frame(app, W, H)` function, so almost everything
  runs headless. On Windows the terminal layer switches the console into
  raw/VT mode with `ctypes` + `msvcrt` and restores it on exit; on Linux/macOS
  it uses `termios` (best effort, not tested here).
- **Tested headlessly with the real model.** Code mode: typed the demo bug-fix
  task and pressed Enter; the permission box was checked on screen for the
  command and for the edit (red/green diff), answered from the keyboard, and
  the agent fixed `math_utils.py` with the tests passing. Also checked: an
  auto-accept run used zero prompts; "Yes, and don't ask again this session"
  turned auto-accept on after the first box; Esc/Ctrl+X during a pending
  `hello.txt` creation stopped the run without creating the file; `N` denied
  the write and the denial showed up in the tool result. Chat mode: real
  streaming replies (word-by-word deltas, token count in the spinner), a real
  second turn that sent the remembered history along, Esc mid-stream leaving
  the partial reply marked `Interrupted`, and a bad model name showing a red
  error. Plus `/help`, `/files`, `/status`, `/auto`, `/mode`, `/clear`, Tab
  switching, Ctrl+J/Home/Delete editing, Ctrl+O, scrolling, and every frame
  fitting with no line wider than the window from 64 x 18 up to 140 x 42. The
  one thing tests cannot check is a live console session, since tests run
  without a TTY.

Honest limits: `qwen2.5-coder:3b` is small. It handles small, clear tasks well
but can make silly mistakes on bigger multi-file tasks (it may forget to print
output or take extra steps); test protection and the read-before-edit rule
catch the worst ones. For harder work you can pass a bigger Ollama model, e.g.
`--model qwen2.5-coder:7b` after `ollama pull qwen2.5-coder:7b` (slower on a
4 GB graphics card, since part of it runs on the CPU/RAM).

## What we measured

**MiniGPT v2 (Lesson 5)**
- 4,839,680 parameters, 6 layers, 8 heads, 256 wide, 384-character context
- 18 million characters of TinyStories (v1: 8M), 4,200 steps
- Validation loss: 4.33 → **0.598** (perplexity 65.8 → **1.82**) in 729s
  (v1: 0.686, perplexity 1.99)
- Writes simple stories; still gets repetitive/wobbly in longer passages

**MiniChat v3 (Lesson 7 — current)**
- Fine-tuned 2,800 steps (~8.4 min, 502s) on 27,500 conversations / 94,854
  user turns (7.56M characters), vocabulary 76 → 78 (added `*` and `+`)
- Validation loss on held-out conversations: 2.026 → **0.105** (perplexity
  7.6 → **1.11**); note the v3 validation set is richer/harder than v2's, so
  the number is not directly comparable to v2's 0.098
- Checkpoint saved at best step 2,600 -> `minichat3.pt`
- `test_minichat.py`: **31/31 checks passed** — memory notebook (7 facts),
  calculator tool (8 cases incl. `17 * (3 + 5) = 136` and divide-by-zero),
  identity/limits, capitals/science/coding facts, 3-step topic follow-ups,
  jokes, stories, and 255/255 single-digit math via the exact calculator
- Real sample session (greedy, temperature 0):

```
You: whats your name
MiniChat: My name is MiniChat. I am a tiny language model trained on your computer.
You: who made you?
MiniChat: I was built by a learner and an AI helper on a laptop, as a project about how language models work.
You: whats your favourite colour
MiniChat: I like blue, the color of the sky.
You: can you write code?
MiniChat: Not yet. I am a tiny chat model, but I can tell you what code, Python and loops are.
You: what is the capital of canada?
MiniChat: The capital city of Canada is Ottawa.
You: what is python?
MiniChat: Python is a popular programming language that people use to build programs and websites.
You: what is a variable?
MiniChat: A variable is a named box that stores a value in a program, like a number or a word.
You: how many planets are in the solar system?
MiniChat: There are 8 planets in our solar system.
You: what is the weather today?
MiniChat: I do not know. I cannot check the weather.
You: tell me about space
MiniChat: Space is huge and full of stars, planets and galaxies.
You: tell me more
MiniChat: The moon is about 384000 kilometers away from Earth.
You: tell me more
MiniChat: There are 8 planets in our solar system, and Jupiter is the largest one.
You: what is 1234 * 5678?
MiniChat: 1234 * 5678 = 7006652.   (exact, from the calculator tool)
```

**SmartChat (Ollama + qwen2.5-coder:3b, `awt_chat.py`)**
- Model: qwen2.5-coder:3b, 1.9 GB, already installed in Ollama; runs locally at
  about 46 tokens/second on the RTX 3050 Ti, 100% private
- Tested: streams word-by-word replies; remembers name/favorite color/notes
  across separate sessions (`data/smart_memory.json`); answers `1234 * 5678 =
  7006652` exactly via the calculator tool; wrote a working Python
  `is_palindrome` function with explanation; explained gravity in plain words
- Honest limits: it is a 3-billion-parameter model, not ChatGPT — it can still
  make mistakes on hard reasoning or long code, and it only knows what was in
  its pretraining plus what you tell it in the chat/memory notebook.

**MiniCode + AWT CODE (Lesson 8 — Ollama + qwen2.5-coder:3b)**
- CLI (`awt_agent.py`): fixed the demo bug in 6 steps — ran the tests, read
  `math_utils.py`, changed `return a - b` to `return a + b`, reran the tests
  (all passed).
- Terminal app (`awt_code.py`): tested headlessly against the real agent
  and real Ollama — keyboard-driven bug-fix run completed with tests passing
  and only `math_utils.py` changed; auto-accept run used 0 prompts; choosing
  "don't ask again" needed only 1 prompt; Esc/Ctrl+X during a pending file
  creation stopped the run and created nothing; chat mode streamed real
  replies, remembered the previous turn, and stopped cleanly mid-reply; frames
  verified from 64x18 to 140x42 (no line wider than the window).

**MiniChat v2 (Lesson 6 — previous, kept as `minichat2.pt` / fallback)**
- Fine-tuned 2,200 steps (~6.5 min) on 23,100 conversations / 73,096 user turns
  (5.42M characters)
- Validation loss on held-out conversations: 2.043 → **0.098** (perplexity
  **1.10**); `test_minichat.py` at the time: 9/10, single-digit math 251/255
- Superseded by v3, which adds more facts, 3-step follow-ups, better natural
  wording, the bigger memory notebook and the exact calculator.

**Where MiniChat still fails (the important lesson)**
- Once a question isn't close to its practice conversations (new topics, long
  reasoning, tricky wording), it guesses — it cannot truly reason.
- Memory outside the notebook is only "reading the transcript again": anything
  that scrolls out of the 384-character window is forgotten by the model.
- Its world knowledge is a small list of practiced facts, not real understanding.
- For real questions, use **SmartChat** — that's why real assistants pair big
  pretrained models with tools like calculators and memory.

## Why this can't compete with ChatGPT

| | MiniChat v3 (from scratch) | SmartChat (Qwen2.5-Coder 3B via Ollama) | ChatGPT-class frontier models |
|---|---|---|---|
| Learnable knobs (rough) | 4.84 million | ~3 billion (pretrained by others) | likely hundreds of billions or more |
| Training text | ~18M story chars + ~7.6M chat chars | trillions of tokens (pretrained) | trillions of tokens + much more |
| Training compute | ~20 minutes on one laptop GPU | already trained; runs locally in seconds | thousands of GPUs for weeks/months |
| Training stages | pre-train + multi-turn fine-tune | pretrained + system prompt + tools | pre-train + SFT + RLHF/preference tuning + safety |
| Tools & memory | calculator, 7-fact notebook | calculator, persistent memory notebook | calculators, web search, long-term memory, vision, code |
| Cost | $0 | $0 (local) | often many millions to hundreds of millions of dollars |

Same ideas; completely different scale and polish.

## Your realistic path to "my own ChatGPT"

1. **Use SmartChat now:** a real local open-weight model with conversation
   memory, a calculator tool and an honest prompt — genuinely useful and private.
2. **Keep learning by building:** extend SmartChat with web search, document
   search (RAG), or new tools, or try fine-tuning a small open model.
3. **Truly compete:** that's a company-sized effort — huge data pipeline,
   massive GPU cluster, post-training research, evaluation, safety, and serving
   infrastructure.

## Possible next lessons

- **Add document search (RAG)** to SmartChat so it can answer questions about your files.
- **Add a web search tool** to SmartChat and MiniCode so they can look things up.
- **Let SmartChat run code safely** (a sandboxed Python tool) to check its own answers.
- **Scale MiniGPT further** — more layers/data, or a real subword tokenizer so
  more conversation fits in the context window.
- **MathMate** — the original step-by-step math helper plan is in
  [`MATHMATE_PLAN.md`](MATHMATE_PLAN.md).

## Environment

- Project folder: `C:\Users\super\ai-journey`
- Virtual env: `.venv` (Python 3.14, PyTorch 2.11 with CUDA)
- Hardware: i7-11800H, 16 GB RAM, RTX 3050 Ti Laptop (4 GB VRAM)
