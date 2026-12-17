# talk_to_minigpt.py -- Write stories with MiniGPT (v1 from lesson3, or v2 from lesson5).
#
# Usage:
#   .\.venv\Scripts\python.exe talk_to_minigpt.py
#   .\.venv\Scripts\python.exe talk_to_minigpt.py "Once upon a time"
#   .\.venv\Scripts\python.exe talk_to_minigpt.py "One day, a cat" --temperature 0.9
#
# Uses minigpt2.pt if it exists (4.84M knobs, 384-char context, 18M story chars),
# otherwise falls back to minigpt.pt (3.23M knobs). This is a text CONTINUER,
# not a chatbot: give it the start of a story and it keeps writing.

import argparse
from pathlib import Path

import torch

from minigpt import GPTConfig, MiniGPT

HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "minigpt2.pt" if (HERE / "minigpt2.pt").exists() else HERE / "minigpt.pt"


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model = MiniGPT(GPTConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint["vocab"], device


def encode(text, stoi):
    # Our character dictionary came from children's stories, so it does not
    # include every symbol (for example '?'). Silently skip unknown characters.
    return [stoi[c] for c in text if c in stoi]


def decode(ids, itos):
    return "".join(itos[int(i)] for i in ids)


def write_story(model, vocab, device, prompt, max_new=320, temperature=0.8, top_k=40, seed=None):
    stoi = {ch: i for i, ch in enumerate(vocab)}
    itos = {i: ch for i, ch in enumerate(vocab)}

    if not prompt.strip():
        prompt = "Once upon a time"

    # Keep only characters the model knows, so the generated text and the
    # prompt line up exactly when we cut the prompt back off.
    clean_prompt = "".join(c for c in prompt if c in stoi)
    if not clean_prompt:
        return "(Your prompt used no characters the model knows. Try normal English text.)"

    if seed is not None:
        torch.manual_seed(seed)

    x = torch.tensor([encode(clean_prompt, stoi)], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=max_new, temperature=temperature, top_k=top_k)
    text = decode(out[0].tolist(), itos)

    # The model separates stories with a blank line, so stop at the first one.
    body = text[len(clean_prompt):]
    end = body.find("\n\n")
    if end != -1:
        body = body[:end]
    return clean_prompt + body


def main():
    parser = argparse.ArgumentParser(description="Write a story with MiniGPT.")
    parser.add_argument("prompt", nargs="*", help="story starter (omit for interactive mode)")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="0.5 = safe/repetitive, 0.8 = balanced, 1.1 = wild")
    parser.add_argument("--top-k", type=int, default=40,
                        help="only pick from the k most likely next characters")
    parser.add_argument("--max-new", type=int, default=320,
                        help="maximum number of characters to write")
    parser.add_argument("--seed", type=int, default=None, help="set a seed for repeatable results")
    args = parser.parse_args()

    model, vocab, device = load_model()

    if args.prompt:
        prompt = " ".join(args.prompt)
        print(write_story(model, vocab, device, prompt,
                          max_new=args.max_new, temperature=args.temperature,
                          top_k=args.top_k, seed=args.seed))
        return

    print("MiniGPT story writer")
    print("Type the start of a story, and MiniGPT will keep it going.")
    print("Commands: /temp 0.9 changes creativity, /quit exits.\n")

    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if prompt.lower() in {"/quit", "/exit", "quit", "exit"}:
            print("Bye!")
            break

        if prompt.startswith("/temp"):
            parts = prompt.split()
            try:
                args.temperature = float(parts[1])
                print(f"(temperature is now {args.temperature})\n")
            except (IndexError, ValueError):
                print("(usage: /temp 0.9)\n")
            continue

        if not prompt:
            continue

        story = write_story(model, vocab, device, prompt,
                            max_new=args.max_new, temperature=args.temperature,
                            top_k=args.top_k, seed=args.seed)
        print(f"\nMiniGPT: {story}\n")


if __name__ == "__main__":
    main()
