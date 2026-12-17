# chat_with_minichat.py -- Talk with MiniChat v3 (the from-scratch tiny chat).
#
# Usage:
#   .\.venv\Scripts\python.exe chat_with_minichat.py
#   .\.venv\Scripts\python.exe chat_with_minichat.py --temperature 0.4
#
# For the GENUINELY smart assistant (Ollama + qwen2.5-coder:3b, can write real
# code and answer anything), run:  .\.venv\Scripts\python.exe smart_chat.py
#
# MiniChat v3 is a 4.84-million-knob model trained from scratch (lesson5.py)
# and fine-tuned on 27,500 richer multi-turn conversations (lesson7.py), with
# a memory notebook (7 facts) and an exact calculator tool around it.
#
# Commands: /clear  (start a new conversation)
#           /temp 0.4  (0 = steady, higher = more random; default 0)
#           /quit   (exit)

import argparse
from pathlib import Path

from multichat import DEFAULT_CHECKPOINT, ChatEngine

HERE = Path(__file__).resolve().parent
CHECKPOINT = DEFAULT_CHECKPOINT


def main():
    parser = argparse.ArgumentParser(description="Have a multi-turn chat with MiniChat.")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 = always pick the best guess; 0.3-0.5 = more varied wording")
    args = parser.parse_args()

    engine = ChatEngine(CHECKPOINT)
    model_size = engine.model.num_params()
    context = engine.config.block_size

    print("MiniChat -- your tiny multi-turn chat assistant, built from scratch")
    print(f"{model_size:,} knobs | sees about {context} characters of conversation")
    print("Memory notebook: name, color, age, city, favorite animal, food, hobby")
    print("Calculator: exact arithmetic of any size (e.g. 'what is 1234 * 5678?')")
    print("Commands: /clear (new conversation), /temp 0.4, /help, /quit")
    print("Want a much smarter assistant that can write code? Run: smart_chat.py\n")
    print("Try: 'my name is ali' then 'whats my name?'")
    print("     'can you write code?' or 'what is the capital of canada?'")
    print("     'tell me about space' then 'tell me more' then 'tell me more'")
    print("     'tell me a joke' then 'tell me another joke'\n")

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user:
            continue

        command = user.lower()
        if command in {"/quit", "/exit", "quit", "exit"}:
            print("MiniChat: Bye! Come back soon.\n")
            break
        if command in {"/clear", "/reset", "clear", "reset"}:
            engine.reset()
            print("(New conversation started. I forgot the old turns.)\n")
            continue
        if command in {"/help", "help"}:
            print("Memory: 'my name is Ali', 'my favorite color is blue', 'i am 12 years old',")
            print("        'i live in new york', 'my favorite animal is cat', 'my favorite food is pizza', 'my hobby is drawing'")
            print("Ask later: 'whats my name?', 'what is my favorite color?', 'how old am i?', 'where do i live?'")
            print("Math: ask anything like 'what is 1234 * 5678?' or 'what is (12 + 9) * 2?'")
            print("Ask me: 'whats your name', 'who made you?', 'can you write code?', 'what is python?'")
            print("Ask for a story or joke, then say 'tell me another story' / 'tell me another joke'.")
            print("Ask 'tell me about space' (or cats, ocean, dinosaurs, birds, music, books...) then 'tell me more'.")
            print("Commands: /clear, /temp 0.4, /quit")
            print("For a much smarter assistant with real coding ability, run: smart_chat.py\n")
            continue
        if command.startswith("/temp"):
            parts = user.split()
            try:
                args.temperature = float(parts[1])
                print(f"(temperature is now {args.temperature})\n")
            except (IndexError, ValueError):
                print("(usage: /temp 0.4)\n")
            continue

        answer = engine.reply(user, temperature=args.temperature)
        print(f"MiniChat: {answer}\n")


if __name__ == "__main__":
    main()
