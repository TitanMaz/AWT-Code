# lesson1.py -- Your first neural network, built from nothing.
#
# TASK: teach a single "neuron" to predict whether a student PASSES an exam
# based on how many hours they studied.
#
# A neuron is just this formula:
#
#     prediction = sigmoid(w * x + b)
#
#   x  = hours studied          (the input)
#   w  = weight                 (how much hours matter)
#   b  = bias                   (baseline tendency to pass)
#   sigmoid(z) squashes any number into a probability between 0 and 1.
#
# "LEARNING" = show examples, measure how wrong we are, nudge w and b in the
# direction that makes us less wrong. Repeat a few thousand times.
#
# That's it. That's the whole secret behind ChatGPT, just with way more
# neurons and way more nudges.

import math
import random

random.seed(42)

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# ---------------------------------------------------------------- data
# (hours studied, passed?) -- 1 = pass, 0 = fail.
# Imagine this came from past students.
data = [
    (0.5, 0), (1.0, 0), (1.5, 0), (2.0, 0), (2.5, 0), (3.0, 0), (3.5, 0),
    (4.0, 1), (4.5, 1), (5.0, 1), (5.5, 1), (6.0, 1), (6.5, 1), (7.0, 1),
    (7.5, 1), (8.0, 1), (8.5, 1), (9.0, 1),
]

# ---------------------------------------------------------------- the neuron
# Start with a clueless guess.
w = 0.01
b = 0.0
learning_rate = 0.5     # how big each nudge is
epochs = 2000           # how many times we go over the data

def loss_for_all():
    """How wrong are we overall? Lower = better."""
    total = 0.0
    for x, y in data:
        p = sigmoid(w * x + b)
        total += (p - y) ** 2
    return total / len(data)

print("Before training (clueless):")
print(f"  weight w = {w:.3f}, bias b = {b:.3f}, loss = {loss_for_all():.3f}")
print()

# ---------------------------------------------------------------- training
for epoch in range(epochs):
    grad_w = 0.0
    grad_b = 0.0

    for x, y in data:
        p = sigmoid(w * x + b)          # 1. guess
        err = p - y                     # 2. how wrong?
        slope = 2 * err * p * (1 - p)   # 3. which way is "less wrong"?
        grad_w += slope * x
        grad_b += slope

    grad_w /= len(data)
    grad_b /= len(data)

    w -= learning_rate * grad_w         # 4. nudge
    b -= learning_rate * grad_b

    if epoch in (0, 99, 499, 999, 1999):
        print(f"  epoch {epoch:>4}: w = {w:7.3f}, b = {b:7.3f}, loss = {loss_for_all():.4f}")

print()
print("After training:")
print(f"  weight w = {w:.3f}, bias b = {b:.3f}, loss = {loss_for_all():.4f}")
print()
print("What our neuron now predicts:")
for hours in [1, 2, 3, 4, 5, 6, 8]:
    p = sigmoid(w * hours + b)
    verdict = "PASS" if p >= 0.5 else "fail"
    bar = "#" * int(p * 20)
    print(f"  study {hours}h -> {p*100:5.1f}% chance of passing  {verdict:4} |{bar}")
