# MathMate — original plan (paused)

This was the original project goal before we pivoted to building a general mini-LLM.
It is kept here so no work is lost — the calculator and web-app ideas make a great later chapter.

**Original goal:** a student types in a math problem and gets a clear, step-by-step solution.

## The big secret about math AIs

Language models predict text — they don't actually compute. Real math AIs
(ChatGPT's math mode, Photomath, Khanmigo) are a *team* of two things:

1. **A language model** — reads the problem, explains the steps in plain English
2. **A calculator** — Python/SymPy does the exact math so the answer is always right

## Original roadmap

| # | Lesson | What you build | Ties to MathMate |
|---|--------|----------------|------------------|
| 1 | ✅ Done | One neuron predicts pass/fail from study hours | Core learning loop |
| 2 | ✅ Done | Digit recognizer on your GPU — 97.42% accuracy in 28s | Real neural nets + GPU |
| 3 | | Mini-GPT trained from scratch on arithmetic | How LLMs work, and why they struggle with math |
| 4 | | Fine-tune a small open LLM on step-by-step math solutions | The "explainer" brain |
| 5 | | Give the model a calculator tool (Python/SymPy) | Exact answers, no arithmetic slips |
| 6 | | MathMate web app: type a problem → get steps | The finished product |

## Note

Lesson 3 and Lesson 4 in the main roadmap now cover "how LLMs work" and
"fine-tuning a tiny model on conversations". Lesson 5 (giving MiniChat a real
calculator tool) and Lesson 6 (a web app) are still available as next steps.
