# test_minichat.py -- Automatic health check for MiniChat (v3, or v2 if that is installed).
#
# Run:  .\.venv\Scripts\python.exe test_minichat.py
# Tests: memory notebook, calculator tool, knowledge/identity/limits,
#        follow-ups, stories, jokes, and all 255 single-digit math facts.

import re

from multichat import DEFAULT_CHECKPOINT, ChatEngine

engine = ChatEngine(DEFAULT_CHECKPOINT)
print(f"Testing {DEFAULT_CHECKPOINT.name}\n")


def convo(lines):
    return [a for _, a in engine.run(lines)]


passed = total = 0


def check(label, condition):
    global passed, total
    total += 1
    passed += bool(condition)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def show(lines, answers):
    for line, reply in zip(lines, answers):
        print(f"    You: {line}\n    MiniChat: {reply}")


print("1) Memory notebook (name, color, city, age)")
lines = ["hello", "my name is ali", "my favorite color is green", "i live in sydney",
         "i am 12 years old", "whats my name", "what is my favorite color?",
         "where do i live?", "how old am i?", "bye"]
ans = convo(lines)
show(lines, ans)
check("remembers name = Ali", "ali" in ans[5].lower())
check("remembers favorite color = green", "green" in ans[6].lower())
check("remembers city = Sydney", "sydney" in ans[7].lower())
check("remembers age = 12", "12" in ans[8])

print("\n2) Memory notebook (animal, food, hobby) + blank-memory honesty")
lines = ["my favorite animal is red panda", "my favorite food is pizza",
         "my hobby is drawing", "what is my favorite animal?",
         "what is my favorite food?", "whats my hobby?", "bye"]
ans = convo(lines)
show(lines, ans)
check("remembers favorite animal = red panda", "red panda" in ans[3].lower())
check("remembers favorite food = pizza", "pizza" in ans[4].lower())
check("remembers hobby = drawing", "drawing" in ans[5].lower())
blank = convo(["what is my name?"])[0]
print(f"    You: what is my name?\n    MiniChat: {blank}")
check("says when it does not know a fact yet", "not told" in blank.lower() or "have not" in blank.lower())

print("\n3) Calculator tool (any size arithmetic)")
cases = [
    ("what is 12 + 9?", lambda r: "21" in r),
    ("what is 25 * 4?", lambda r: "100" in r),
    ("what is 17 * (3 + 5)?", lambda r: "136" in r),
    ("what is 2 plus 3 times 4?", lambda r: "14" in r),
    ("subtract 7 from 20", lambda r: "13" in r),
    ("what is 10 / 4?", lambda r: "2.5" in r),
    ("what is 10 / 0?", lambda r: "divide by zero" in r.lower()),
    ("what is 12 + 9?", lambda r: r.strip() == "12 + 9 = 21."),
]
for q, test in cases:
    reply = convo([q])[0]
    print(f"    You: {q}\n    MiniChat: {reply}")
    check(f"calculator: {q}", test(reply))

print("\n4) Identity, knowledge and honest limits")
lines = ["whats your name", "who made you?", "whats your favourite colour",
         "can you write code?", "what is the capital of canada?", "what is python?",
         "what is a variable?", "how many planets are in the solar system?",
         "what is the weather today?", "bye"]
ans = convo(lines)
show(lines, ans)
check("knows its name is MiniChat", "minichat" in ans[0].lower())
check("knows who made it", any(w in ans[1].lower() for w in ["learner", "laptop", "built", "created"]))
check("answers favorite color sensibly", any(w in ans[2].lower() for w in ["blue", "green"]))
check("honest about coding limits", any(w in ans[3].lower() for w in ["too small", "not yet", "cannot write", "can explain"]))
check("capital of canada = Ottawa", "ottawa" in ans[4].lower())
check("python = programming language", "programming language" in ans[5].lower())
check("variable stores a value", "stores a value" in ans[6].lower())
check("8 planets in solar system", "8 planets" in ans[7].lower())
check("honest about weather", "cannot check" in ans[8].lower() or "do not know" in ans[8].lower())

print("\n5) Follow-ups: topic (3 steps), jokes, stories")
lines = ["tell me about space", "tell me more", "tell me more",
         "tell me a joke", "tell me another joke",
         "tell me a story", "tell me another story", "thanks", "bye"]
ans = convo(lines)
show(lines, ans)
check("space step 1 mentions stars/planets", any(w in ans[0].lower() for w in ["stars", "planets"]))
check("space step 2 mentions moon/384000", any(w in ans[1].lower() for w in ["moon", "384000"]))
check("space step 3 mentions 8 planets/Jupiter", any(w in ans[2].lower() for w in ["8 planets", "jupiter"]))
check("second joke differs from first", ans[4].lower() != ans[3].lower())
check("second story differs and is a story",
      ans[6].lower() != ans[5].lower() and "once upon a time" in ans[6].lower())

print("\n6) All 255 single-digit math facts (calculator is exact)")
ok = 0
for symbol, combos, op in [
    ("+", [(a, b) for a in range(10) for b in range(10)], lambda a, b: a + b),
    ("-", [(a, b) for a in range(10) for b in range(a + 1)], lambda a, b: a - b),
    ("*", [(a, b) for a in range(10) for b in range(10)], lambda a, b: a * b),
]:
    good = 0
    for a, b in combos:
        engine.reset()
        reply = engine.reply(f"what is {a} {symbol} {b}?")
        nums = re.findall(r"-?\d+", reply)
        if nums and int(nums[-1]) == op(a, b):
            good += 1
    print(f"    {symbol}: {good}/{len(combos)}")
    ok += good
check(f"all 255 math facts: {ok}/255", ok == 255)

print(f"\nResult: {passed}/{total} checks passed.")
