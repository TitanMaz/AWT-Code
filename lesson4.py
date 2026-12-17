# lesson4.py -- Turn the story-writer into a chat assistant (instruction tuning).
#
# In lesson 3, MiniGPT learned general English by reading stories. It learned
# to CONTINUE text: give it "Once upon a time" and it writes a story.
#
# But a chat assistant needs a different skill: see a request, then ANSWER it.
# Teaching that is called "instruction tuning" or "supervised fine-tuning" (SFT).
# ChatGPT does the same thing after its huge pre-training run:
#
#   1. PRE-TRAIN on huge amounts of text        -> learn language & knowledge
#   2. FINE-TUNE on conversations               -> learn to be a helpful assistant
#   3. (ChatGPT extra) learn from human ratings -> be safer and nicer
#
# Here we do steps 1 and 2 in miniature:
#   - Start from your trained minigpt.pt
#   - Show it 25,600 simple "User: ... / Assistant: ..." conversations
#   - Nudge its knobs so it starts replying like a helpful (tiny) assistant
#
# Run:   .\.venv\Scripts\python.exe chat_data.py    (once, to build the data)
#        .\.venv\Scripts\python.exe lesson4.py
# Takes about 2 minutes on your RTX 3050 Ti.

import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from minigpt import GPTConfig, MiniGPT

HERE = Path(__file__).resolve().parent
BASE_CHECKPOINT = HERE / "minigpt.pt"          # story-writer from lesson 3
CHAT_CHECKPOINT = HERE / "minichat.pt"         # chat assistant from this lesson
TRAIN_FILE = HERE / "data" / "chat_train.txt"
VAL_FILE = HERE / "data" / "chat_val.txt"

BLOCK_SIZE = 256
BATCH_SIZE = 32
MAX_ITERS = 3200
EVAL_INTERVAL = 200
EVAL_ITERS = 15
LEARNING_RATE = 1.2e-3      # gentler than pre-training: don't wreck what it knows
MIN_LR = 3e-5
WARMUP_ITERS = 100
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
DROPOUT = 0.02              # tiny randomness while fine-tuning
SEED = 2026

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"Training on: {device.upper()} ({gpu_name})\n")


# ======================================================== STEP 1: LOAD & EXPAND
print("Step 1: loading the story-trained MiniGPT and chat data...")
base = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=True)
old_vocab = base["vocab"]

train_text = TRAIN_FILE.read_text(encoding="utf-8")
val_text = VAL_FILE.read_text(encoding="utf-8")

# The story model never saw '?', '+' or '*'. We add any missing characters as
# brand-new tokens. Their meaning vectors start random and are learned below.
missing = sorted(set(train_text + val_text) - set(old_vocab))
vocab = old_vocab + missing
vocab_size = len(vocab)
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}

train_ids = torch.tensor([stoi[c] for c in train_text], dtype=torch.long)
val_ids = torch.tensor([stoi[c] for c in val_text], dtype=torch.long)

print(f"  base vocabulary: {len(old_vocab)} characters")
print(f"  new characters added: {missing!r}")
print(f"  new vocabulary size: {vocab_size}")
print(f"  training conversations: {train_text.count('User:'):,} ({len(train_text):,} characters)")
print(f"  validation conversations: {val_text.count('User:'):,} ({len(val_text):,} characters)\n")


# ======================================================== STEP 2: LOAD THE BRAIN
# Build the model with the slightly larger vocabulary, then copy in all the
# old trained weights. Only the rows for the new characters are fresh.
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
state["lm_head.weight"] = new_emb      # tied weights: input and output share rows
model.load_state_dict(state)
assert model.tok_emb.weight.data_ptr() == model.lm_head.weight.data_ptr()

n_params = model.num_params()
print("Step 2: loaded MiniGPT from lesson 3 and widened its dictionary.")
print(f"  {n_params:,} learnable knobs")
print(f"  Starting point: validation loss on chat data (before fine-tuning)...")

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
print(f"  before fine-tuning: train loss {start_losses['train']:.3f}, val loss {start_losses['val']:.3f}\n")


# ======================================================== STEP 3: FINE-TUNE
def learning_rate_at(it):
    if it < WARMUP_ITERS:
        return LEARNING_RATE * (it + 1) / WARMUP_ITERS
    progress = (it - WARMUP_ITERS) / max(1, MAX_ITERS - WARMUP_ITERS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR + cosine * (LEARNING_RATE - MIN_LR)


optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY
)

print("Step 3: fine-tuning on conversations...")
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
                    "config": asdict(cfg),
                    "vocab": vocab,
                    "best_val": best_val,
                    "step": it,
                },
                CHAT_CHECKPOINT,
            )
        print(
            f"  {it:>5} | {losses['train']:>7.3f} | {val_loss:>7.3f} | "
            f"{math.exp(val_loss):>6.2f} | {lr:>9.6f} | {time.time() - t0:>5.0f}s{mark}"
        )

print(f"\n  Best chat validation loss: {best_val:.3f} at step {best_step} (perplexity {math.exp(best_val):.2f}).")
print(f"  Saved to {CHAT_CHECKPOINT.name}\n")


# ======================================================== STEP 4: TALK TO IT
checkpoint = torch.load(CHAT_CHECKPOINT, map_location=device, weights_only=True)
model = MiniGPT(GPTConfig(**checkpoint["config"])).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()
vocab = checkpoint["vocab"]
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}
newline_id = stoi["\n"]


def clean_user(text):
    """Make input look like the training prompts."""
    return "".join(c for c in text.lower().strip() if c in stoi)


def reply(user, max_new=220, temperature=0.0):
    """Generate one assistant reply. temperature=0 means always pick the top guess."""
    prompt = f"User: {clean_user(user)}\nAssistant:"
    ids = [stoi[c] for c in prompt]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    # Stop as soon as the model writes a newline: its answer is finished.
    out = model.generate(x, max_new_tokens=max_new, temperature=temperature,
                         top_k=20 if temperature > 0 else None, stop_id=newline_id)
    text = "".join(itos[int(i)] for i in out[0].tolist())
    return text[len(prompt):].strip()


print("Step 4: talking to MiniChat (greedy decoding, no randomness)...\n")
showcase = [
    "hello",
    "how are you?",
    "what is your name?",
    "what can you do?",
    "what is the capital of france?",
    "what is 7 + 8?",
    "what is 9 * 6?",
    "how many legs does a spider have?",
    "tell me a joke",
    "tell me a story",
    "i am sad",
    "thank you",
]
for q in showcase:
    print(f"  User: {q}")
    print(f"  MiniChat: {reply(q)}\n")

# A little quiz. Each answer passes if the reply contains at least one expected
# key word/number. (We check meaning, not exact wording, because the same
# question can be answered correctly in several ways.)
quiz = [
    ("hello", ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"]),
    ("how are you?", ["fine", "well", "great", "okay", "happy"]),
    ("what is your name?", ["minichat"]),
    ("what is 7 + 8?", ["15"]),
    ("what is 9 * 6?", ["54"]),
    ("what is 5 - 2?", ["3"]),
    ("what is the capital of france?", ["paris"]),
    ("what is the capital of japan?", ["tokyo"]),
    ("what do cows say?", ["moo"]),
    ("what color is grass?", ["green"]),
    ("what is the opposite of hot?", ["cold"]),
    ("what do bees make?", ["honey"]),
    ("how many legs does a spider have?", ["8"]),
    ("how many hours are in a day?", ["24"]),
    ("what is the first month of the year?", ["january"]),
    ("what planet do we live on?", ["earth"]),
    ("what is the weather today?", ["do not know"]),
    ("what time is it?", ["do not know"]),
    ("who is the president?", ["do not know"]),
    ("tell me a joke", ["?"]),
    ("tell me a story", ["once upon a time"]),
    ("i am sad", ["sorry", "here for you"]),
    ("thank you", ["welcome", "pleasure", "no problem", "glad"]),
    ("goodbye", ["bye", "good night", "take care", "see you"]),
]
correct = 0
for question, expected_any in quiz:
    answer = reply(question).lower()
    correct += int(any(word in answer for word in expected_any))
print(f"Quiz: {correct} / {len(quiz)} answers contained the right idea ({correct / len(quiz) * 100:.0f}%).\n")

# ======================================================== STEP 5: LIMITS
# Now try things that were NOT in the lesson data. A tiny model often fails
# here, and that is a very important lesson: it learned patterns from its
# examples, not general reasoning. Real assistants use much more data and
# tools (like a calculator) for exactly this reason.
print("Step 5: testing questions that were NOT in the training data (expect mistakes)...\n")
ood = [
    "what is the capital of canada?",
    "what is 12 + 9?",
    "what is 15 - 4?",
    "how many legs does a horse have?",
    "who wrote romeo and juliet?",
    "tell me about the ocean.",
]
for q in ood:
    print(f"  User: {q}")
    print(f"  MiniChat: {reply(q)}\n")

print("Done! Run chat_with_minichat.py to talk to MiniChat yourself.")
print("Remember: it is 3.2 million knobs and 25,600 scripted chats -- tiny,")
print("but it shows the exact same pre-train -> fine-tune recipe as ChatGPT.")
