# multi_chat_data.py -- Practice conversations for Lesson 6 (multi-turn MiniChat).
#
# Lesson 4 taught MiniChat to answer ONE message at a time. Real chatting needs
# more:
#   - many turns in a row (hello -> how are you -> tell me a joke -> thanks -> bye)
#   - remembering what you said earlier ("my name is Alex" ... "what is my name?")
#   - follow-ups ("tell me a joke" ... "tell me another one"; "tell me about cats" ... "tell me more")
#
# This script writes ~23,000 multi-turn conversations in the format:
#
#   User: hello
#   Assistant: Hello! How can I help you today?
#
#   User: my name is alex
#   Assistant: Nice to meet you, Alex! I will remember your name.
#
#   User: what is my name?
#   Assistant: Your name is Alex.
#
# Run:  .\.venv\Scripts\python.exe multi_chat_data.py

import random
from pathlib import Path

import chat_data as cd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
TRAIN_FILE = DATA_DIR / "multi_chat_train.txt"
VAL_FILE = DATA_DIR / "multi_chat_val.txt"
MAX_CONV_CHARS = 380   # keep each conversation inside MiniGPT v2's 384-char window


# ---------------------------------------------------------------- pools
def uniq(pairs):
    return list(dict.fromkeys(pairs))


def build_pools(seed=123):
    rng = random.Random(seed)
    return {
        "greet": cd.make_greetings(rng, 300),
        "how": cd.make_how_are_you(rng, 200),
        "ident": cd.make_identity(rng, 250),
        "caps": cd.make_capabilities(rng, 200),
        "thanks": cd.make_thanks(rng, 200),
        "bye": cd.make_goodbye(rng, 200),
        "add": cd.make_addition(rng, 400),
        "sub": cd.make_subtraction(rng, 300),
        "mul": cd.make_multiplication(rng, 350),
        "facts": cd.make_facts(rng, 400),
        "unknown": cd.make_unknowns(rng, 250),
        "stories": uniq(cd.make_stories(rng, 800)),
        "jokes": uniq(cd.make_jokes(rng, 400)),
        "emotions": cd.make_emotions(rng, 250),
        "extras": cd.make_extras(rng, 250),
    }


POOLS = build_pools()
MID_POOL = uniq(
    POOLS["how"] + POOLS["ident"] + POOLS["caps"] + POOLS["add"] + POOLS["sub"]
    + POOLS["mul"] + POOLS["facts"] + POOLS["unknown"] + POOLS["jokes"]
    + POOLS["emotions"] + POOLS["extras"]
)
ALL_POOL = uniq(
    MID_POOL + POOLS["greet"] + POOLS["thanks"] + POOLS["bye"] + POOLS["stories"]
)
SHORT_POOL = uniq(
    POOLS["how"] + POOLS["ident"] + POOLS["caps"] + POOLS["unknown"] + POOLS["extras"]
)


# ---------------------------------------------------------------- formatting helpers
def fmt(turns):
    return "\n\n".join(f"User: {u}\nAssistant: {a}" for u, a in turns)


def add_turn(turns, pair):
    """Append a turn only if the whole conversation still fits the context window."""
    if pair is None:
        return False
    u, a = pair
    if not u or not a:
        return False
    if len(fmt(turns + [(u, a)])) <= MAX_CONV_CHARS:
        turns.append((u, a))
        return True
    return False


def pick(pool, avoid=None):
    for _ in range(8):
        pair = pool[random.randrange(len(pool))]
        if avoid is None or pair[1] != avoid:
            return pair
    return pool[random.randrange(len(pool))]


def add_random(turns, pool):
    last_a = turns[-1][1] if turns else None
    for _ in range(10):
        pair = pick(pool, avoid=last_a)
        if add_turn(turns, pair):
            return True
    return False


def greet(turns, rng, prob=0.65):
    if rng.random() < prob:
        add_random(turns, POOLS["greet"])


def close(turns, rng, thanks_prob=0.25, bye_prob=0.3):
    if rng.random() < thanks_prob:
        add_random(turns, POOLS["thanks"])
    if rng.random() < bye_prob:
        add_random(turns, POOLS["bye"])


# ---------------------------------------------------------------- memory
NAMES = ["alex", "sam", "lily", "tom", "maya", "max", "mia", "ben", "anna", "leo",
         "zoe", "jack", "emma", "noah", "sara", "liam", "ava", "ella", "ryan",
         "chloe", "adam", "nina", "omar", "priya", "lucas", "hana", "ruby", "finn"]
COLORS = ["red", "blue", "green", "yellow", "purple", "pink", "orange", "black",
          "white", "brown", "gold", "silver"]
AGES = [str(a) for a in range(5, 18)]
CITIES = ["sydney", "melbourne", "london", "paris", "tokyo", "new york", "los angeles",
          "toronto", "chicago", "seattle", "austin", "boston", "rome", "berlin",
          "madrid", "dubai", "singapore", "mumbai", "delhi", "perth"]

MEMORY = {
    "name": {
        "values": NAMES,
        "sets": ["my name is {v}", "i am {v}", "call me {v}", "you can call me {v}"],
        "set_replies": [
            "Nice to meet you, {V}! How can I help you today?",
            "Hello, {V}! I will remember your name.",
            "Nice to meet you, {V}! What would you like to talk about?",
        ],
        "asks": ["what is my name?", "do you remember my name?",
                 "what did i say my name was?", "what is my name"],
        "ask_replies": ["Your name is {V}.", "You told me your name is {V}.", "You are {V}."],
    },
    "color": {
        "values": COLORS,
        "sets": ["my favorite color is {v}", "my favourite color is {v}",
                 "i like the color {v}"],
        "set_replies": [
            "{V} is a lovely color! I will remember that.",
            "Great choice! {V} is a nice color.",
            "I like {v} too! I will remember that.",
        ],
        "asks": ["what is my favorite color?", "what is my favourite color?",
                 "what color do i like?"],
        "ask_replies": ["Your favorite color is {v}.", "You told me your favorite color is {v}."],
    },
    "age": {
        "values": AGES,
        "sets": ["i am {v} years old", "my age is {v}"],
        "set_replies": ["Nice! {v} is a great age. I will remember that.",
                        "Wow, {v} years old! Thanks for telling me."],
        "asks": ["how old am i?", "what is my age?", "do you remember how old i am?"],
        "ask_replies": ["You are {v} years old.", "You told me you are {v} years old."],
    },
    "city": {
        "values": CITIES,
        "sets": ["i live in {v}"],
        "set_replies": ["{V} sounds like a nice place! I will remember that.",
                        "{V} is a wonderful place. I will remember that."],
        "asks": ["where do i live?", "what city do i live in?", "do you remember where i live?"],
        "ask_replies": ["You live in {V}.", "You told me you live in {V}."],
    },
}


def memory_set(field, value):
    spec = MEMORY[field]
    user = random.choice(spec["sets"]).format(v=value)
    reply = random.choice(spec["set_replies"]).format(v=value, V=value.title())
    return (user, reply)


def memory_ask(field, value):
    spec = MEMORY[field]
    user = random.choice(spec["asks"])
    reply = random.choice(spec["ask_replies"]).format(v=value, V=value.title())
    return (user, reply)


def make_memory_conv(rng):
    """e.g. hello -> my name is alex -> what is my name? -> my favorite color is green -> ..."""
    turns = []
    if rng.random() < 0.7:
        add_turn(turns, pick(POOLS["greet"]))

    fields = rng.sample(list(MEMORY), k=rng.choice([1, 1, 1, 2]))
    items = [(f, rng.choice(MEMORY[f]["values"])) for f in fields]

    # Build a sequence of events, always setting a fact before asking about it.
    events = []
    if len(items) == 1:
        f, v = items[0]
        events = [("set", f, v), ("ask", f, v)]
        if rng.random() < 0.5:
            events.insert(1, ("chat", None, None))
    else:
        (f1, v1), (f2, v2) = items
        style = rng.random()
        if style < 0.4:      # both sets first, then both asks (tests longer memory)
            events = [("set", f1, v1), ("set", f2, v2), ("ask", f1, v1), ("ask", f2, v2)]
        elif style < 0.75:
            events = [("set", f1, v1), ("ask", f1, v1), ("set", f2, v2), ("ask", f2, v2)]
        else:
            events = [("set", f1, v1), ("ask", f1, v1), ("chat", None, None),
                      ("set", f2, v2), ("ask", f2, v2)]

    for kind, f, v in events:
        if kind == "set":
            add_turn(turns, memory_set(f, v))
        elif kind == "ask":
            add_turn(turns, memory_ask(f, v))
        else:
            add_random(turns, SHORT_POOL)

    if len(turns) < 2:
        add_turn(turns, memory_set(fields[0], items[0][1]))
        add_turn(turns, memory_ask(fields[0], items[0][1]))

    if rng.random() < 0.3:
        add_random(turns, POOLS["thanks"])
    if rng.random() < 0.35:
        add_random(turns, POOLS["bye"])
    return fmt(turns)


# ---------------------------------------------------------------- small-talk chains
def make_chain_conv(rng):
    turns = []
    if rng.random() < 0.85:
        add_random(turns, POOLS["greet"])
    for _ in range(rng.randint(1, 3)):
        add_random(turns, MID_POOL)
    close(turns, rng)
    if not turns:
        add_random(turns, POOLS["greet"])
    return fmt(turns)


# ---------------------------------------------------------------- follow-ups
TOPIC_FACTS = [
    ("cats", "Cats are small furry animals that love to nap and purr.",
     "Cats have sharp claws and can see very well in the dark."),
    ("dogs", "Dogs are friendly animals that love to play and go for walks.",
     "Dogs have a great sense of smell and can hear sounds from far away."),
    ("space", "Space is huge and full of stars, planets, and galaxies.",
     "The moon is about 384000 kilometers away from Earth."),
    ("the ocean", "The ocean is full of salty water and amazing sea animals.",
     "The deepest part of the ocean is called the Mariana Trench."),
    ("dinosaurs", "Dinosaurs were huge animals that lived on Earth millions of years ago.",
     "Birds are the closest living relatives of dinosaurs today."),
    ("birds", "Birds are animals with feathers, wings, and beaks.",
     "Many birds can fly, and some birds can even learn to talk."),
    ("trees", "Trees give us shade, clean air, and homes for many animals.",
     "A tree can live for hundreds of years and grow very tall."),
    ("rainbows", "A rainbow is a colorful arch that appears when sunlight shines through rain.",
     "Rainbows usually have seven colors, from red to violet."),
    ("robots", "Robots are machines that can be programmed to do jobs by themselves.",
     "Some robots help build cars, and some even explore space."),
    ("music", "Music is a mix of sounds and rhythms that people love to hear.",
     "People can make music by singing or playing instruments like pianos and drums."),
    ("books", "Books are pages of words that tell stories or share facts.",
     "Reading books can help you learn new things and use your imagination."),
    ("the sun", "The sun is the star at the center of our solar system.",
     "The sun gives Earth light and heat, which helps plants and animals live."),
]
FOLLOWUPS = ["tell me more", "tell me more about that", "what else?",
             "tell me another fact.", "more please", "tell me more please."]


def make_story_followup(rng):
    for _ in range(40):
        s1 = rng.choice(POOLS["stories"])
        s2 = rng.choice(POOLS["stories"])
        if s1[1] == s2[1]:
            continue
        follow = rng.choice(["tell me another story", "another one", "one more story",
                             "another story please", "can you tell me another story?"])
        core = [(s1[0], s1[1]), (follow, s2[1])]
        if len(fmt(core)) <= MAX_CONV_CHARS - 12:
            break
    else:
        core = [rng.choice(POOLS["stories"])]
    turns = []
    if rng.random() < 0.3:
        add_random(turns, POOLS["greet"])
    for pair in core:
        add_turn(turns, pair)
    if rng.random() < 0.2:
        add_random(turns, POOLS["thanks"])
    return fmt(turns)


def make_joke_followup(rng):
    turns = []
    if rng.random() < 0.4:
        add_random(turns, POOLS["greet"])
    j1 = pick(POOLS["jokes"])
    add_turn(turns, j1)
    for _ in range(10):
        j2 = pick(POOLS["jokes"], avoid=j1[1])
        follow = rng.choice(["tell me another joke", "another one", "one more joke",
                             "another joke please", "make me laugh again"])
        if add_turn(turns, (follow, j2[1])):
            break
    if rng.random() < 0.35:
        add_random(turns, POOLS["thanks"])
    if rng.random() < 0.2:
        add_random(turns, POOLS["bye"])
    return fmt(turns)


def make_topic_followup(rng):
    turns = []
    if rng.random() < 0.4:
        add_random(turns, POOLS["greet"])
    topic, fact1, fact2 = rng.choice(TOPIC_FACTS)
    q = rng.choice([f"tell me about {topic}", f"what can you tell me about {topic}?",
                    f"tell me something about {topic}."])
    add_turn(turns, (q, fact1))
    for _ in range(10):
        follow = rng.choice(FOLLOWUPS)
        if add_turn(turns, (follow, fact2)):
            break
    if rng.random() < 0.25:
        add_random(turns, POOLS["thanks"])
    return fmt(turns)


def make_single_conv(rng):
    return fmt([pick(ALL_POOL)])


# ---------------------------------------------------------------- assemble
def build_dataset(seed, counts=None):
    rng = random.Random(seed)
    random.seed(seed)
    if counts is None:
        counts = {"single": 2800, "chain": 8000, "memory": 8000,
                  "story": 1500, "joke": 1000, "topic": 1800}
    builders = {
        "single": make_single_conv,
        "chain": make_chain_conv,
        "memory": make_memory_conv,
        "story": make_story_followup,
        "joke": make_joke_followup,
        "topic": make_topic_followup,
    }
    convs = []
    for kind, n in counts.items():
        for _ in range(n):
            convs.append(builders[kind](rng))
    rng.shuffle(convs)
    return convs


def main():
    DATA_DIR.mkdir(exist_ok=True)
    train_convs = build_dataset(seed=3030)
    val_convs = build_dataset(seed=4040, counts={"single": 40, "chain": 80, "memory": 90,
                                                 "story": 25, "joke": 15, "topic": 50})
    train_text = "\n\n".join(train_convs) + "\n\n"
    val_text = "\n\n".join(val_convs) + "\n\n"
    TRAIN_FILE.write_text(train_text, encoding="utf-8")
    VAL_FILE.write_text(val_text, encoding="utf-8")

    n_turns = train_text.count("User:")
    print(f"Wrote {TRAIN_FILE.name}: {len(train_convs):,} conversations, "
          f"{n_turns:,} user turns, {len(train_text):,} characters")
    print(f"Wrote {VAL_FILE.name}: {len(val_convs):,} conversations, {len(val_text):,} characters\n")
    print("Sample multi-turn conversations:\n")
    for i in (0, 1, 2):
        print(train_convs[i])
        print("-" * 60)


if __name__ == "__main__":
    main()
