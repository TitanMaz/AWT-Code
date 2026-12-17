# lesson7.py -- Fine-tune MiniGPT v2 into MiniChat v3 (the "smarter" tiny chat).
#
# Lesson 6 gave MiniChat multi-turn conversation and a small memory. Tests then
# showed it still stumbled on natural wording ("whats your name"), had only a
# handful of facts, and knew nothing about coding or its own limits.
#
# Lesson 7 fine-tunes the same 4.84M-knob MiniGPT v2 on 27,500 richer
# conversations (94,854 user turns, 7.56M characters):
#   - 7 memory facts: name, favorite color, age, city, favorite animal, food, hobby
#   - 22 world capitals, 45+ science/world facts, 20 simple coding explanations
#   - honest answers about limits ("can you write code?") and identity ("who made you?")
#   - 20 topics with 3-step follow-ups ("tell me about space" -> "tell me more" x2)
#   - more jokes, stories, emotions and small talk
#
# The chat engine around the model also gains a calculator and a bigger memory
# notebook (see multichat.py + calculator.py).
#
# Run:  .\.venv\Scripts\python.exe lesson7.py     (~8-9 minutes on RTX 3050 Ti)
# Needs: minigpt2.pt (from lesson5.py) and data/multi_chat_v3_*.txt
# Saves: minichat3.pt

import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from minigpt import GPTConfig, MiniGPT

HERE = Path(__file__).resolve().parent
BASE_CHECKPOINT = HERE / "minigpt2.pt"
CHAT_CHECKPOINT = HERE / "minichat3.pt"
TRAIN_FILE = HERE / "data" / "multi_chat_v3_train.txt"
VAL_FILE = HERE / "data" / "multi_chat_v3_val.txt"

BLOCK_SIZE = 384
BATCH_SIZE = 32
MAX_ITERS = 2800
EVAL_INTERVAL = 200
EVAL_ITERS = 15
LEARNING_RATE = 1.2e-3
MIN_LR = 3e-5
WARMUP_ITERS = 150
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
DROPOUT = 0.02
SEED = 7171

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"Training on: {device.upper()} ({gpu_name})\n")

# ---------------------------------------------------------------- load data
print("Step 1: loading MiniGPT v2 and the v3 practice conversations...")
base = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=True)
old_vocab = base["vocab"]
train_text = TRAIN_FILE.read_text(encoding="utf-8")
val_text = VAL_FILE.read_text(encoding="utf-8")

missing = sorted(set(train_text + val_text) - set(old_vocab))
vocab = old_vocab + missing
vocab_size = len(vocab)
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}

train_ids = torch.tensor([stoi[c] for c in train_text], dtype=torch.long)
val_ids = torch.tensor([stoi[c] for c in val_text], dtype=torch.long)

n_user_turns = train_text.count("User:")
n_val_turns = val_text.count("User:")
print(f"  base vocabulary: {len(old_vocab)} characters; adding {missing!r} -> {vocab_size}")
print(f"  training text: {len(train_text):,} characters, {n_user_turns:,} user turns")
print(f"  validation text: {len(val_text):,} characters, {n_val_turns:,} user turns\n")

# ---------------------------------------------------------------- load model
cfg = GPTConfig(**base["config"])
cfg.vocab_size = vocab_size
cfg.block_size = BLOCK_SIZE
cfg.dropout = DROPOUT
model = MiniGPT(cfg).to(device)

state = base["model"]
old_emb = state["tok_emb.weight"].clone()
extra_emb = torch.empty(len(missing), cfg.n_embd).normal_(mean=0.0, std=0.02)
new_emb = torch.cat([old_emb, extra_emb], dim=0)
state["tok_emb.weight"] = new_emb
state["lm_head.weight"] = new_emb
model.load_state_dict(state)
assert model.tok_emb.weight.data_ptr() == model.lm_head.weight.data_ptr()

n_params = model.num_params()
print("Step 2: loaded MiniGPT v2 and made room for the math symbols (* and +).")
print(f"  {n_params:,} learnable knobs; context window {BLOCK_SIZE} characters\n")


def get_batch(split):
    data = train_ids if split == "train" else val_ids
    starts = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([data[i:i + BLOCK_SIZE] for i in starts])
    y = torch.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


start_losses = estimate_loss()
print("Step 3: fine-tuning MiniChat v3...")
print(f"  starting val loss: {start_losses['val']:.3f}")
print(f"  {'step':>5} | {'train':>7} | {'val':>7} | {'ppl':>6} | {'lr':>9} | {'time':>6}")
print("  " + "-" * 55)


def learning_rate_at(it):
    if it < WARMUP_ITERS:
        return LEARNING_RATE * (it + 1) / WARMUP_ITERS
    progress = (it - WARMUP_ITERS) / max(1, MAX_ITERS - WARMUP_ITERS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR + cosine * (LEARNING_RATE - MIN_LR)


optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY
)

best_val = float("inf")
best_step = -1
t0 = time.time()

for it in range(MAX_ITERS):
    lr = learning_rate_at(it)
    for group in optimizer.param_groups:
        group["lr"] = lr

    x, y = get_batch("train")
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()

    if it % EVAL_INTERVAL == 0 or it == MAX_ITERS - 1:
        losses = estimate_loss()
        val_loss = losses["val"]
        mark = ""
        if val_loss < best_val:
            best_val, best_step = val_loss, it
            mark = "  <- best so far, saving"
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "vocab": vocab,
                    "best_val": best_val,
                    "step": it,
                },
                CHAT_CHECKPOINT,
            )
        print(
            f"  {it:>5} | {losses['train']:>7.3f} | {val_loss:>7.3f} | "
            f"{math.exp(val_loss):>6.2f} | {lr:>9.6f} | {time.time() - t0:>5.0f}s{mark}",
            flush=True,
        )

print(f"\n  Best validation loss {best_val:.3f} at step {best_step} ({time.time() - t0:.0f}s).")
print(f"  Saved to {CHAT_CHECKPOINT.name}\n")

# ---------------------------------------------------------------- test chats
from multichat import ChatEngine  # noqa: E402

engine = ChatEngine(CHAT_CHECKPOINT, device=device)


def show_conversation(title, lines):
    print("=" * 72)
    print(title)
    print("=" * 72)
    exchanges = engine.run(lines)
    for user, answer in exchanges:
        print(f"You: {user}")
        print(f"MiniChat: {answer}\n")
    return exchanges


conv_a = show_conversation(
    "Chat 1: identity, honest limits, knowledge, code questions",
    ["hello", "whats your name", "who made you?", "whats your favourite colour",
     "can you write code?", "what is the capital of canada?", "what is python?",
     "what is a variable?", "thanks", "bye"],
)
conv_b = show_conversation(
    "Chat 2: the bigger memory notebook + calculator",
    ["hi", "my name is ali", "my favorite animal is red panda",
     "my favorite food is pizza", "my hobby is drawing", "whats my name?",
     "what is my favorite animal?", "what is my favorite food?",
     "whats my hobby?", "what is 12 + 9?", "what is 25 * 4?", "bye"],
)
conv_c = show_conversation(
    "Chat 3: 3-step topic follow-ups + jokes",
    ["tell me about space", "tell me more", "tell me more",
     "tell me a joke", "tell me another joke", "bye"],
)
conv_d = show_conversation(
    "Chat 4: story follow-up + old knowledge still there",
    ["tell me a story", "tell me another story", "what is the capital of japan?",
     "how many days are in a week?", "what do cows say?", "bye"],
)

checks = []
ans_a = [a for _, a in conv_a]
ans_b = [a for _, a in conv_b]
ans_c = [a for _, a in conv_c]
ans_d = [a for _, a in conv_d]
checks.append(("says its name is MiniChat", "minichat" in ans_a[1].lower()))
checks.append(("knows who made it (laptop/learner)", any(w in ans_a[2].lower() for w in ["learner", "laptop", "built", "created"])))
checks.append(("answers favourite colour sensibly", any(w in ans_a[3].lower() for w in ["blue", "green"])))
checks.append(("honest about coding limits", any(w in ans_a[4].lower() for w in ["too small", "not yet", "cannot write", "can explain"])))
checks.append(("capital of canada = Ottawa", "ottawa" in ans_a[5].lower()))
checks.append(("python described as programming language", "programming language" in ans_a[6].lower()))
checks.append(("variable = stores a value", "stores a value" in ans_a[7].lower()))
checks.append(("remembers name Ali", "ali" in ans_b[5].lower()))
checks.append(("remembers animal red panda", "red panda" in ans_b[6].lower()))
checks.append(("remembers food pizza", "pizza" in ans_b[7].lower()))
checks.append(("remembers hobby drawing", "drawing" in ans_b[8].lower()))
checks.append(("calculator 12 + 9 = 21", ans_b[9].strip() == "12 + 9 = 21."))
checks.append(("calculator 25 * 4 = 100", "100" in ans_b[10]))
checks.append(("space fact 1 mentions stars/planets", any(w in ans_c[0].lower() for w in ["stars", "planets"])))
checks.append(("space fact 2 mentions moon/384000", any(w in ans_c[1].lower() for w in ["moon", "384000"])))
checks.append(("space fact 3 mentions 8 planets/Jupiter", any(w in ans_c[2].lower() for w in ["8 planets", "jupiter"])))
checks.append(("second joke differs from first", ans_c[4].lower() != ans_c[3].lower()))
checks.append(("second story differs and is a story", ans_d[1].lower() != ans_d[0].lower() and "once upon a time" in ans_d[1].lower()))
checks.append(("capital of japan = Tokyo", "tokyo" in ans_d[2].lower()))
checks.append(("7 days in a week", "7 days" in ans_d[3].lower()))
checks.append(("cows say moo", "moo" in ans_d[4].lower()))

print("=" * 72)
print("Automatic checks:")
for label, ok in checks:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
print(f"Score: {sum(ok for _, ok in checks)} / {len(checks)}\n")

print("Done! Run chat_with_minichat.py (MiniChat v3) or smart_chat.py (Ollama assistant).")
