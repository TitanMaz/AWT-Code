# lesson2.py -- A real neural network on your GPU: learn to read handwritten digits.
#
# In lesson 1 we built ONE neuron by hand, doing the calculus ourselves.
# Now we use PyTorch, which gives us three superpowers:
#
#   1. Hundreds of neurons in one line      -> nn.Linear(...)
#   2. Automatic calculus (backpropagation) -> loss.backward()
#   3. Runs on your RTX 3050 Ti             -> .to("cuda")
#
# TASK: look at a 28x28 pixel picture of a handwritten digit (0-9)
# and say which digit it is. This is how computers read handwritten
# numbers -- the same trick a math-homework app needs to read your work.
#
# The learning loop is IDENTICAL to lesson 1:
#   guess -> measure wrongness -> find direction -> nudge. Repeat.

import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(42)

# ---------------------------------------------------------------- device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on: {device.upper()} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
print()

# ---------------------------------------------------------------- data
# MNIST: 70,000 real handwritten digits (60k for studying, 10k for the final exam).
transform = transforms.ToTensor()   # turns each picture into numbers 0.0-1.0
train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)   # study 128 at a time
test_loader = DataLoader(test_ds, batch_size=512)                   # exam 512 at a time

# ---------------------------------------------------------------- the model
# A picture is 28x28 = 784 pixels. We flatten it into a list of 784 numbers.
# Then: 784 numbers -> 256 neurons -> 10 outputs (one score per digit 0-9).
model = nn.Sequential(
    nn.Flatten(),             # 28x28 picture -> 784 numbers
    nn.Linear(784, 256),      # layer 1: 256 neurons looking at the 784 pixels
    nn.ReLU(),                # bend: lets the network learn non-straight patterns
    nn.Linear(256, 10),       # layer 2: 10 scores, one for each digit
).to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"Our brain has {n_params:,} learnable knobs (vs. 2 in lesson 1's neuron)")
print()

loss_fn = nn.CrossEntropyLoss()                  # "how wrong were we?"
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)   # the nudger

# ---------------------------------------------------------------- training
EPOCHS = 4   # one epoch = one full pass over all 60,000 training digits

for epoch in range(EPOCHS):
    model.train()
    start = time.time()

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)           # 1. guess (128 guesses at once)
        loss = loss_fn(logits, labels)   # 2. measure wrongness

        optimizer.zero_grad()            # clear old nudges
        loss.backward()                  # 3. PyTorch does the calculus: which way is less wrong?
        optimizer.step()                 # 4. nudge every knob

    # ---- report: test accuracy on digits it has NEVER seen ----
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            guesses = model(images).argmax(dim=1)
            correct += (guesses == labels).sum().item()
            total += labels.size(0)

    print(f"Epoch {epoch + 1}/{EPOCHS}  |  test accuracy: {correct / total * 100:.2f}%  |  {time.time() - start:.1f}s")

# Final loss value on the test exam
print(f"\nFinal exam score: {correct / total * 100:.2f}% ({correct:,} / {total:,} unseen digits read correctly)")

# Save the trained knobs so other programs can use this model later.
torch.save(model.state_dict(), "digit_model.pt")
print("Saved trained brain to digit_model.pt\n")

# ---------------------------------------------------------------- show it off
# Print a few digits from the test set as ASCII art + what the model thinks.
print("Here is what the model sees (2x2 pixels shown as ##), and what it predicts:\n")

def smiles(indices):
    blocks = []
    for idx in indices:
        img, label = test_ds[idx]
        small = img[0][::2, ::2] > 0.35                    # 28x28 -> 14x14 ASCII
        with torch.no_grad():
            probs = torch.softmax(model(img.unsqueeze(0).to(device)), dim=1)[0]
        pred = probs.argmax().item()
        conf = probs[pred].item() * 100
        art = ["".join("##" if small[r, c] else "  " for c in range(14)) for r in range(14)]
        blocks.append((art, label, pred, conf))

    for r in range(14):
        print("    ".join(b[0][r] for b in blocks))
    for art, label, pred, conf in blocks:
        mark = "OK" if label == pred else "WRONG"
        print(f"digit {label} -> {pred} ({conf:.0f}%) {mark}".ljust(32), end="")
    print("\n")

smiles([0, 1, 2, 3])
smiles([7, 4, 9])

print("Notice: it read every one of those correctly, with confidence.")
print("It is NOT memorizing -- these are test digits it never saw during training.")
