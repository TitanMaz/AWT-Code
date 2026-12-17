# lesson3.py -- Train your first language model from scratch!
#
# Lesson 1: one neuron learned pass/fail from study hours.
# Lesson 2: a small network learned to read handwritten digits.
# Lesson 3 (this file): a small Transformer learns to write English stories.
#
# THE BIG IDEA
# ------------
# A language model does ONE thing, over and over:
#
#     "Here is some text. What character is most likely to come next?"
#
# At first it guesses randomly. Training shows it real stories and nudges its
# millions of knobs so its next guess is a little better. Do that millions of
# times and it starts to produce grammatically correct, even charming stories.
#
# ChatGPT works the same way, except it uses word pieces ("tokens") instead of
# characters, has hundreds of billions of knobs instead of 3 million, and learns
# from trillions of words instead of 8 million characters.
#
# WHAT HAPPENS IN THIS FILE
# -------------------------
#   Step 1  Load and clean simple stories (TinyStories)
#   Step 2  Build a dictionary: every character <-> a number
#   Step 3  Create the model (MiniGPT from minigpt.py)
#   Step 4  Train: guess -> measure wrongness -> nudge -> repeat
#   Step 5  Save the trained brain to disk
#   Step 6  Ask it to write brand-new stories!
#
# Run it:   .\.venv\Scripts\python.exe lesson3.py
# It takes about 5 minutes on your RTX 3050 Ti.

import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from minigpt import GPTConfig, MiniGPT

# ---------------------------------------------------------------- settings
HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "tinystories_valid.txt"
CHECKPOINT = HERE / "minigpt.pt"

TRAIN_CHARS = 8_000_000    # how much text to learn from (~10,000 short stories)
VAL_STORIES = 300          # stories held back as the "final exam"
BLOCK_SIZE = 256           # how many characters the model sees at once
BATCH_SIZE = 32            # how many chunks to study at once
MAX_ITERS = 5000           # how many "study + nudge" steps to take
EVAL_INTERVAL = 250        # how often to check progress
EVAL_ITERS = 20            # how many batches to average for each check
LEARNING_RATE = 3e-3       # starting nudge size
MIN_LR = 1e-4              # final nudge size (we slowly cool down)
WARMUP_ITERS = 100         # start gently so training doesn't blow up
WEIGHT_DECAY = 0.1         # gentle pressure to keep knobs small (less memorizing)
GRAD_CLIP = 1.0            # safety brake on huge nudges
SEED = 1337

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"Training on: {device.upper()} ({gpu_name})\n")


# ================================================================ STEP 1: DATA
# TinyStories is a public dataset of simple stories written with tiny kids in
# mind. That is perfect for a tiny model: the language is simple enough to
# learn from only a few million characters.
def clean_text(text: str) -> str:
    """Convert fancy unicode punctuation to plain ASCII so our dictionary stays small."""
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
raw = DATA_FILE.read_text(encoding="utf-8")
raw = clean_text(raw)
all_stories = [s.strip() for s in raw.split("<|endoftext|>")]
# Keep complete-looking stories only (skip a few broken fragments).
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

# Validation stories come AFTER the training ones, so the model has never seen them.
val_start = len(train_stories)
val_stories = all_stories[val_start:val_start + VAL_STORIES]

train_text = "\n\n".join(train_stories)
val_text = "\n\n".join(val_stories)

print(f"  {len(train_stories):,} training stories ({len(train_text):,} characters)")
print(f"  {len(val_stories)} validation stories ({len(val_text):,} characters)")
print("  Example story:")
print("   ", train_stories[0][:180].replace("\n", " ").strip(), "...\n")


# ============================================================ STEP 2: TOKENIZER
# A computer cannot read letters, so we give every character an ID number.
# This is what "tokenizing" means. Real chat models use chunks of words (like
# "un" + "believ" + "able") to be faster, but characters are the same idea.
print("Step 2: building the tokenizer...")
vocab = sorted(set(train_text + val_text))
stoi = {ch: i for i, ch in enumerate(vocab)}   # string -> integer
itos = {i: ch for i, ch in enumerate(vocab)}   # integer -> string
vocab_size = len(vocab)

print(f"  vocabulary size = {vocab_size} characters")
print(f"  {vocab!r}\n")


def encode(text: str):
    """Text -> list of numbers."""
    return [stoi[c] for c in text]


def decode(ids):
    """List of numbers -> text."""
    return "".join(itos[int(i)] for i in ids)


train_ids = torch.tensor(encode(train_text), dtype=torch.long)
val_ids = torch.tensor(encode(val_text), dtype=torch.long)
print(f"  'Once' becomes {encode('Once')} -> {decode(encode('Once'))!r}\n")


# ================================================================ STEP 3: MODEL
# The model itself lives in minigpt.py so this file stays focused on training.
# It is a small GPT-style Transformer: embeddings -> 4 attention blocks -> predictions.
config = GPTConfig(
    vocab_size=vocab_size,
    block_size=BLOCK_SIZE,
    n_layer=4,
    n_head=4,
    n_embd=256,
    dropout=0.1,
)
model = MiniGPT(config).to(device)

n_params = model.num_params()
random_loss = math.log(vocab_size)

print("Step 3: building MiniGPT...")
print(f"  {n_params:,} learnable knobs ({n_params / 1e6:.2f} million)")
print(f"  context window: {BLOCK_SIZE} characters")
print(f"  layers: {config.n_layer}, attention heads: {config.n_head}, width: {config.n_embd}")
print(f"  If it guessed randomly, loss would be ln({vocab_size}) = {random_loss:.2f}")
print("  (Loss = how surprised the model is by the true next character. Lower = better.)\n")


# ================================================================ STEP 4: TRAIN
# Each training step:
#   1. Pick 32 random chunks of text from the stories.
#   2. Ask the model to predict the next character at every position.
#   3. Measure surprise (cross-entropy loss).
#   4. Backpropagation computes which way to nudge every knob.
#   5. The optimizer takes a small step in that direction.
def get_batch(split):
    """Return (inputs, targets): targets are just inputs shifted one character later."""
    data = train_ids if split == "train" else val_ids
    starts = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([data[i:i + BLOCK_SIZE] for i in starts])
    y = torch.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    """Measure average loss on training and validation data without learning from it."""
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
    """Warm up for 100 steps, then smoothly cool down along a cosine curve."""
    if it < WARMUP_ITERS:
        return LEARNING_RATE * (it + 1) / WARMUP_ITERS
    progress = (it - WARMUP_ITERS) / max(1, MAX_ITERS - WARMUP_ITERS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR + cosine * (LEARNING_RATE - MIN_LR)


optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY
)

print("Step 4: training...")
print("  (watch val loss fall. 'ppl' = perplexity = e^loss = how many characters it feels unsure between.)")
print(f"  {'step':>5} | {'train':>7} | {'val':>7} | {'ppl':>6} | {'lr':>9} | {'time':>6}")
print("  " + "-" * 55)

best_val = float("inf")
best_step = -1
t0 = time.time()
tokens_seen = 0

for it in range(MAX_ITERS):
    lr = learning_rate_at(it)
    for group in optimizer.param_groups:
        group["lr"] = lr

    x, y = get_batch("train")
    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    tokens_seen += x.numel()

    if it % EVAL_INTERVAL == 0 or it == MAX_ITERS - 1:
        losses = estimate_loss()
        val_loss = losses["val"]
        elapsed = time.time() - t0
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
            f"{math.exp(val_loss):>6.2f} | {lr:>9.6f} | {elapsed:>5.0f}s{mark}"
        )

tokens_seen /= 1e6
print(f"\n  Saw {tokens_seen:.1f} million characters in {time.time() - t0:.0f}s.")
print(f"  Best validation loss {best_val:.3f} at step {best_step} (perplexity {math.exp(best_val):.2f}).")
print(f"  Saved to {CHECKPOINT.name}\n")


# ============================================================ STEP 5: GENERATE
# Load the best version and let it dream up new stories, one character at a time.
checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
model = MiniGPT(GPTConfig(**checkpoint["config"])).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()
print(f"Step 5: loaded best model from step {best_step}. Generating unseen stories...\n")


def sample(prompt, max_new_tokens=260, temperature=0.8, top_k=40, seed=0):
    torch.manual_seed(seed)
    start = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(start, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    text = decode(out[0].tolist())
    # Stop at the first blank line (end of a story) so samples stay tidy.
    body = text[len(prompt):]
    end = body.find("\n\n")
    if end != -1:
        body = body[:end]
    return prompt + body


prompts = [
    "Once upon a time",
    "One day, a little dog named Max",
    "Lily and her mom went to the park.",
]
for i, prompt in enumerate(prompts):
    print("-" * 72)
    print(sample(prompt, seed=100 + i).strip())
    print()
print("-" * 72)
print("\nDone! That story was invented character by character by YOUR model.")
print("Next: open talk_to_minigpt.py to write stories together, or ask me for Lesson 4.")
