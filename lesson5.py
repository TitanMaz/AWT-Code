# lesson5.py -- MiniGPT v2: bigger brain, longer memory, more stories.
#
# v1 (lesson3.py) was 3.2M knobs, 4 layers, and could only see 256 characters.
# Here we upgrade everything:
#   - 6 layers (deeper thinking), 256 wide, 8 attention heads
#   - 4.9M knobs (50% bigger)
#   - 384-character context window (better for multi-turn conversations)
#   - 18M characters of stories instead of 8M
#   - 4,200 training steps instead of 5,000, on a bigger model
#
# Same idea as before: read stories, guess the next character, measure how
# wrong, nudge the knobs. Just more of it.
#
# Run:  .\.venv\Scripts\python.exe lesson5.py     (~10 minutes on RTX 3050 Ti)
# Saves: minigpt2.pt

import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from minigpt import GPTConfig, MiniGPT

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "tinystories_valid.txt"
CHECKPOINT = HERE / "minigpt2.pt"

TRAIN_CHARS = 18_000_000
VAL_STORIES = 300
BLOCK_SIZE = 384
BATCH_SIZE = 32
MAX_ITERS = 4200
EVAL_INTERVAL = 400
EVAL_ITERS = 20
LEARNING_RATE = 2.5e-3
MIN_LR = 1e-4
WARMUP_ITERS = 150
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
SEED = 4242

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"Training on: {device.upper()} ({gpu_name})\n")


# ---------------------------------------------------------------- data
def clean_text(text: str) -> str:
    replacements = {
        "\r\n": "\n", "\r": "\n",
        "\x92": "'", "‘": "'", "’": "'",
        "“": '"', "”": '"',
        "–": "-", "—": "-", "…": "...",
        "é": "e", "ñ": "n",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("ascii", "ignore").decode()


print("Step 1: loading stories...")
raw = clean_text(DATA_FILE.read_text(encoding="utf-8"))
all_stories = [s.strip() for s in raw.split("<|endoftext|>")]
all_stories = [
    s for s in all_stories
    if len(s) >= 150 and s[0].isupper() and s.rstrip()[-1] in '.!?"'
]

train_stories, chars_so_far = [], 0
for story in all_stories:
    if chars_so_far >= TRAIN_CHARS:
        break
    train_stories.append(story)
    chars_so_far += len(story)

val_start = len(train_stories)
val_stories = all_stories[val_start:val_start + VAL_STORIES]
train_text = "\n\n".join(train_stories)
val_text = "\n\n".join(val_stories)

print(f"  {len(train_stories):,} training stories ({len(train_text):,} characters)")
print(f"  {len(val_stories)} validation stories ({len(val_text):,} characters)\n")

# ---------------------------------------------------------------- tokenizer
print("Step 2: building the tokenizer...")
vocab = sorted(set(train_text + val_text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}
vocab_size = len(vocab)
train_ids = torch.tensor([stoi[c] for c in train_text], dtype=torch.long)
val_ids = torch.tensor([stoi[c] for c in val_text], dtype=torch.long)
print(f"  vocabulary size = {vocab_size} characters\n")


# ---------------------------------------------------------------- model
config = GPTConfig(
    vocab_size=vocab_size,
    block_size=BLOCK_SIZE,
    n_layer=6,
    n_head=8,
    n_embd=256,
    dropout=0.1,
)
model = MiniGPT(config).to(device)
n_params = model.num_params()
print("Step 3: building MiniGPT v2...")
print(f"  {n_params:,} learnable knobs ({n_params / 1e6:.2f} million)")
print(f"  context window: {BLOCK_SIZE} characters")
print(f"  layers: {config.n_layer}, attention heads: {config.n_head}, width: {config.n_embd}")
print(f"  random-guess loss: ln({vocab_size}) = {math.log(vocab_size):.2f}\n")


# ---------------------------------------------------------------- training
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


def learning_rate_at(it):
    if it < WARMUP_ITERS:
        return LEARNING_RATE * (it + 1) / WARMUP_ITERS
    progress = (it - WARMUP_ITERS) / max(1, MAX_ITERS - WARMUP_ITERS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR + cosine * (LEARNING_RATE - MIN_LR)


optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY
)

print("Step 4: training...")
print(f"  {'step':>5} | {'train':>7} | {'val':>7} | {'ppl':>6} | {'lr':>9} | {'time':>6}")
print("  " + "-" * 55)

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
                    "config": asdict(config),
                    "vocab": vocab,
                    "best_val": best_val,
                    "step": it,
                },
                CHECKPOINT,
            )
        print(
            f"  {it:>5} | {losses['train']:>7.3f} | {val_loss:>7.3f} | "
            f"{math.exp(val_loss):>6.2f} | {lr:>9.6f} | {time.time() - t0:>5.0f}s{mark}",
            flush=True,
        )

print(f"\n  Best validation loss {best_val:.3f} at step {best_step} (perplexity {math.exp(best_val):.2f}).")
print(f"  Total time: {time.time() - t0:.0f}s. Saved to {CHECKPOINT.name}\n")


# ---------------------------------------------------------------- show off
checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
model = MiniGPT(GPTConfig(**checkpoint["config"])).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()


def sample(prompt, max_new_tokens=300, temperature=0.75, top_k=30, seed=0):
    torch.manual_seed(seed)
    start = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=device)
    out = model.generate(start, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    text = "".join(itos[int(i)] for i in out[0].tolist())
    body = text[len(prompt):]
    end = body.find("\n\n")
    if end != -1:
        body = body[:end]
    return prompt + body


print("Step 5: stories written by MiniGPT v2:\n")
for i, prompt in enumerate(["Once upon a time", "One day, a little dog named Max"]):
    print("-" * 72)
    print(sample(prompt, seed=200 + i).strip())
    print()
print("-" * 72)
print("\nDone! minigpt2.pt is ready for lesson6.py (multi-turn chat fine-tuning).")
