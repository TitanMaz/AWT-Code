# chat_data.py -- Create a small "chat lesson" dataset for Lesson 4.
#
# A language model that only reads stories becomes a story-writer.
# To become a chat ASSISTANT it needs to see conversations: a user message,
# then a helpful assistant reply. Real labs use millions of human-written or
# AI-written conversations. We cannot download millions, so we will generate
# a small, varied set of practice conversations with simple templates.
#
# Every example has the same shape:
#
#     User: what is 2 + 3?
#     Assistant: 2 + 3 = 5.
#
# Lesson 4 will fine-tune MiniGPT on these examples so it learns the
# "User:/Assistant:" pattern and a set of simple helpful answers.

import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
TRAIN_FILE = DATA_DIR / "chat_train.txt"
VAL_FILE = DATA_DIR / "chat_val.txt"

# Extra characters that never appeared in the children's stories, but are
# useful for chat (question mark, plus, times). Lesson 4 adds these to the
# model's dictionary as brand-new tokens and learns what they mean.
EXTRA_CHARS = "?+*"


# ---------------------------------------------------------------- simple Q&A
def simple_pairs(rng, n, prompts, replies):
    return [(rng.choice(prompts), rng.choice(replies)) for _ in range(n)]


def make_greetings(rng, n=2000):
    prompts = [
        "hi", "hello", "hey", "hi there", "hello there", "howdy",
        "good morning", "good afternoon", "good evening",
        "hi mini", "hello mini", "hey there", "hi!", "hello!", "hey!",
        "good morning!", "hi mini!", "hello mini!",
    ]
    replies = [
        "Hello! How can I help you today?",
        "Hi there! What would you like to talk about?",
        "Hello! I am happy to see you.",
        "Hey! How can I help?",
        "Good morning! I hope you have a great day.",
        "Good afternoon! What can I do for you?",
        "Good evening! How can I help you?",
        "Hi! Ask me a simple question or ask for a story.",
    ]
    return simple_pairs(rng, n, prompts, replies)


def make_how_are_you(rng, n=1200):
    prompts = [
        "how are you?", "how are you doing?", "how is it going?",
        "how do you feel today?", "how are things?", "are you okay?",
        "are you happy?", "how have you been?",
    ]
    replies = [
        "I am fine, thank you. How can I help you?",
        "I am doing well, thank you for asking.",
        "I feel great! I love to chat with you.",
        "I am just a tiny model, but I am happy to help.",
        "I am okay, thank you. How are you?",
        "I am happy and ready to help you.",
    ]
    return simple_pairs(rng, n, prompts, replies)


def make_identity(rng, n=1600):
    prompts = [
        "what is your name?", "who are you?", "what are you?",
        "what should i call you?", "do you have a name?",
        "tell me about yourself.", "are you a robot?", "are you a computer?",
        "are you an ai?", "are you human?", "are you a real person?",
    ]
    replies = [
        "My name is MiniChat. I am a tiny language model trained on your computer.",
        "I am MiniChat, a tiny language model that lives on your computer.",
        "I am MiniChat, a small AI that learned from simple stories and chat examples.",
        "I am MiniChat. I am not a human. I am a small computer program that predicts text.",
        "I am MiniChat, a tiny chat model. I was trained from scratch to talk with you.",
        "I am a tiny language model called MiniChat. I am still learning.",
    ]
    return simple_pairs(rng, n, prompts, replies)


def make_capabilities(rng, n=1200):
    prompts = [
        "what can you do?", "what are you good at?", "can you help me?",
        "how can you help me?", "what can i ask you?", "what do you know?",
        "can you answer questions?", "can you tell stories?", "what can you help with?",
    ]
    replies = [
        "I can answer simple questions, do easy math, and tell short stories.",
        "I can chat with you about simple things. Ask me a question or ask for a story.",
        "I can help with simple facts, easy math, and small stories. I am still learning.",
        "I can answer a few simple questions and tell short stories. Try me!",
        "I can do easy math and answer simple questions, but I am still a tiny model.",
    ]
    return simple_pairs(rng, n, prompts, replies)


def make_thanks(rng, n=1200):
    prompts = [
        "thank you", "thanks", "thanks a lot", "thank you so much",
        "that was helpful", "i appreciate it", "many thanks", "thanks mini",
        "thank you mini", "thanks!", "thank you!",
    ]
    replies = [
        "You are welcome!", "You are very welcome. Happy to help!",
        "No problem at all!", "My pleasure! Ask me anything else.",
        "You are welcome. I am glad I could help.",
    ]
    return simple_pairs(rng, n, prompts, replies)


def make_goodbye(rng, n=1200):
    prompts = [
        "bye", "goodbye", "see you later", "see you soon", "good night",
        "bye bye", "i have to go", "talk to you later", "goodbye mini",
        "bye!", "goodbye!", "good night!",
    ]
    replies = [
        "Goodbye! Have a nice day.", "See you later! Take care.",
        "Bye! Come back soon.", "Good night! Sleep well.",
        "Goodbye, my friend. Have a wonderful day.",
        "Take care! It was nice talking with you.",
    ]
    return simple_pairs(rng, n, prompts, replies)


# ---------------------------------------------------------------- easy math
# All single-digit addition, subtraction and multiplication facts.
# For math we use one consistent answer format per operation. Earlier we mixed
# three formats, and the tiny model had to learn three ways of saying the same
# fact. One clear format gives every math fact more practice.
def make_addition(rng, n=3200):
    pairs = []
    combos = [(a, b) for a in range(10) for b in range(10)]
    for _ in range(n):
        a, b = rng.choice(combos)
        c = a + b
        q = rng.choice([
            f"what is {a} + {b}?", f"what is {a} plus {b}?",
            f"what is {a} + {b}", f"what is {a} plus {b}",
            f"calculate {a} + {b}.", f"calculate {a} plus {b}.",
            f"add {a} and {b}.", f"please add {a} and {b}.",
            f"what is the sum of {a} and {b}?", f"{a} + {b} = ?",
            f"can you add {a} and {b}?",
        ])
        pairs.append((q, f"{a} + {b} = {c}."))
    return pairs


def make_subtraction(rng, n=2200):
    pairs = []
    combos = [(a, b) for a in range(10) for b in range(a + 1)]
    for _ in range(n):
        a, b = rng.choice(combos)
        c = a - b
        q = rng.choice([
            f"what is {a} - {b}?", f"what is {a} minus {b}?",
            f"what is {a} - {b}", f"what is {a} minus {b}",
            f"subtract {b} from {a}.", f"what is {b} less than {a}?",
            f"what is the difference of {a} and {b}?", f"{a} - {b} = ?",
            f"what is {a} take away {b}?",
        ])
        pairs.append((q, f"{a} - {b} = {c}."))
    return pairs


def make_multiplication(rng, n=2800):
    pairs = []
    combos = [(a, b) for a in range(10) for b in range(10)]
    for _ in range(n):
        a, b = rng.choice(combos)
        c = a * b
        q = rng.choice([
            f"what is {a} * {b}?", f"what is {a} times {b}?",
            f"what is {a} * {b}", f"what is {a} times {b}",
            f"multiply {a} and {b}.", f"what is the product of {a} and {b}?",
            f"{a} * {b} = ?", f"{a} times {b} equals what?",
        ])
        pairs.append((q, f"{a} * {b} = {c}."))
    return pairs


# ---------------------------------------------------------------- simple facts
FACTS = [
    (["what is the capital of france?", "what is the capital city of france?"],
     "The capital of France is Paris."),
    (["what is the capital of japan?", "what is the capital city of japan?"],
     "The capital of Japan is Tokyo."),
    (["what is the capital of italy?", "what is the capital city of italy?"],
     "The capital of Italy is Rome."),
    (["what is the capital of england?", "what is the capital city of england?"],
     "The capital of England is London."),
    (["what color is the sky on a clear day?", "what color is the sky?", "what colour is the sky?"],
     "On a clear day, the sky is blue."),
    (["what color is grass?", "what colour is grass?"],
     "Grass is green."),
    (["what do cows say?", "what sound does a cow make?"],
     "Cows say moo."),
    (["what do cats say?", "what sound does a cat make?"],
     "Cats say meow."),
    (["what do dogs say?", "what sound does a dog make?"],
     "Dogs say woof."),
    (["how many days are in a week?", "how many days in a week?"],
     "There are 7 days in a week."),
    (["how many months are in a year?", "how many months in a year?"],
     "There are 12 months in a year."),
    (["how many hours are in a day?", "how many hours in a day?"],
     "There are 24 hours in a day."),
    (["how many minutes are in an hour?", "how many minutes in an hour?"],
     "There are 60 minutes in an hour."),
    (["how many legs does a cat have?", "how many legs does a kitten have?"],
     "A cat has 4 legs."),
    (["how many legs does a dog have?", "how many legs does a puppy have?"],
     "A dog has 4 legs."),
    (["how many legs does a spider have?"],
     "A spider has 8 legs."),
    (["how many legs does an octopus have?"],
     "An octopus has 8 legs."),
    (["how many legs does a bird have?"],
     "A bird has 2 legs."),
    (["how many legs does a chicken have?"],
     "A chicken has 2 legs."),
    (["what is the opposite of hot?", "what is the opposite of warm?"],
     "The opposite of hot is cold."),
    (["what is the opposite of cold?"],
     "The opposite of cold is hot."),
    (["what is the opposite of big?"],
     "The opposite of big is small."),
    (["what is the opposite of small?"],
     "The opposite of small is big."),
    (["what is the opposite of up?"],
     "The opposite of up is down."),
    (["what is the opposite of down?"],
     "The opposite of down is up."),
    (["what is the opposite of happy?"],
     "The opposite of happy is sad."),
    (["what is the opposite of sad?"],
     "The opposite of sad is happy."),
    (["what is the opposite of day?"],
     "The opposite of day is night."),
    (["what is the opposite of night?"],
     "The opposite of night is day."),
    (["what do bees make?", "where does honey come from?"],
     "Bees make honey."),
    (["what do birds use to fly?", "what body part helps a bird fly?"],
     "Birds use their wings to fly."),
    (["what is frozen water called?", "what is water when it freezes?"],
     "Frozen water is called ice."),
    (["what do we use to see?", "which body part helps us see?"],
     "We use our eyes to see."),
    (["how many colors are in a rainbow?", "how many colours are in a rainbow?"],
     "There are 7 colors in a rainbow."),
    (["what is the first month of the year?", "what month comes first?"],
     "The first month of the year is January."),
    (["what is the last month of the year?", "what month comes last?"],
     "The last month of the year is December."),
    (["how many seasons are in a year?", "how many seasons in a year?"],
     "There are 4 seasons in a year."),
    (["what planet do we live on?", "what planet is our home?"],
     "We live on planet Earth."),
    (["what do plants need to grow?", "what helps a plant grow?"],
     "Plants need water and sunlight to grow."),
    (["how many letters are in the english alphabet?", "how many letters in the alphabet?"],
     "There are 26 letters in the English alphabet."),
]


def make_facts(rng, n=2600):
    return [(rng.choice(prompts), answer) for prompts, answer in rng.choices(FACTS, k=n)]


# ---------------------------------------------------------------- honest unknowns
UNKNOWNS = [
    (["what is the weather today?", "what is the weather like?", "how is the weather?"],
     "I do not know. I cannot check the weather."),
    (["will it rain today?", "will it rain tomorrow?"],
     "I do not know. I cannot check the weather."),
    (["what time is it?", "what is the time?"],
     "I do not know. I cannot tell the time."),
    (["who is the president?", "who is the prime minister?"],
     "I do not know. I cannot keep up with the news."),
    (["what is the news today?", "what is happening in the world?"],
     "I do not know. I cannot read the news."),
    (["what is the score of the game?", "who is winning the game?"],
     "I do not know. I cannot watch the game."),
    (["what is my name?", "who am i?"],
     "I do not know your name. You have not told me."),
    (["where am i?", "what city am i in?"],
     "I do not know where you are. I am just a tiny computer program."),
    (["what is the meaning of life?", "why are we here?"],
     "That is a big question. I am too small to know the answer."),
    (["tell me about quantum physics.", "what is quantum physics?"],
     "I do not know about quantum physics. I am a tiny model and I only know simple things."),
    (["who won the world cup?", "who won the football match?"],
     "I do not know. I cannot watch sports."),
    (["what is the stock market doing?", "should i buy a stock?"],
     "I do not know. I cannot check the stock market."),
    (["how do i cook pasta?", "how do i bake a cake?"],
     "I do not know how to cook. I am only a small chat model."),
    (["what is the best phone?", "what is the best car?"],
     "I do not know. I do not have opinions about things like that."),
    (["what is the newest movie?", "what is a good movie to watch?"],
     "I do not know. I cannot watch movies or read the news."),
    (["what is the population of the world?", "how many people live on earth?"],
     "I do not know the exact number. I am a tiny model and I cannot look it up."),
    (["what is the weather on mars?", "is there life on mars?"],
     "I do not know. I am a tiny model and I cannot check."),
    (["how do i get to the moon?", "how do i become rich?"],
     "I do not know. That is too hard for a tiny model like me."),
]


def make_unknowns(rng, n=1500):
    return [(rng.choice(qs), answer) for qs, answer in rng.choices(UNKNOWNS, k=n)]


# ---------------------------------------------------------------- stories & fun
def make_stories(rng, n=1400):
    prompts = [
        "tell me a story", "can you tell me a story?", "tell me a short story.",
        "tell me a bedtime story.", "tell me a story about a cat.",
        "tell me a story about a dog.", "tell me a story about a rabbit.",
        "tell me a story about a robot.", "i want a story.", "tell me something fun.",
        "tell me a story about a turtle.", "tell me a story about a star.",
        "please tell me a story.", "can you tell me a bedtime story?",
    ]
    replies = [
        "Once upon a time, a little rabbit named Ben found a lost blue mitten. He gave it to a shivering mouse, and the mouse smiled with joy.",
        "Once upon a time, a tiny turtle named Tim wanted to run fast. He practiced every day, and soon he could run faster than all his friends.",
        "Once upon a time, a girl named Maya planted a seed. She watered it every day, and it grew into a tall sunflower that smiled at the sun.",
        "Once upon a time, a little robot named Pip lost his red ball. A kind bird helped him find it under a big green tree.",
        "Once upon a time, a puppy named Max saw a bright butterfly. He chased it through the garden and made a new friend.",
        "Once upon a time, a cat named Luna found a shiny key. She opened a small door and found a room full of toys to share.",
        "Once upon a time, a little star named Sam was afraid of the dark. The moon told him a funny story, and Sam shone brighter than ever.",
        "Once upon a time, two friends named Tom and Mia built a castle from blocks. They laughed and played until the sun went down.",
        "Once upon a time, a duck named Daisy found a round red apple. She shared it with her friends, and they all had a sweet snack.",
        "Once upon a time, a small bear named Bo wanted a big hug. His mom gave him the biggest hug in the forest, and Bo felt warm and safe.",
    ]
    return simple_pairs(rng, n, prompts, replies)


def make_jokes(rng, n=900):
    prompts = [
        "tell me a joke", "do you know a joke?", "make me laugh",
        "say something funny", "tell me a funny joke", "got any jokes?",
        "tell me a joke please.", "can you tell me a joke?",
    ]
    replies = [
        "Why did the chicken cross the road? To get to the other side!",
        "What do you call a sleepy cat? A cat nap!",
        "Why did the teddy bear say no to dessert? Because she was stuffed!",
        "What did the ocean say to the beach? Nothing, it just waved!",
        "Why did the banana go to the doctor? Because it was not peeling well!",
        "What do you call a fish with no eyes? A fsh!",
        "Why did the cookie go to the nurse? Because it felt crummy!",
        "What is a cat's favorite color? Purr-ple!",
    ]
    return simple_pairs(rng, n, prompts, replies)


def make_emotions(rng, n=1400):
    groups = [
        (["i am sad", "i feel sad", "i am feeling sad", "i feel blue"],
         ["I am sorry you are sad. Take a deep breath. I hope you feel better soon.",
          "I am here for you. It is okay to feel sad sometimes.",
          "I am sorry. Would you like a happy story or a joke?"]),
        (["i am tired", "i feel tired", "i am so tired"],
         ["You should rest and drink some water. I hope you feel better soon.",
          "It sounds like you need a break. Be kind to yourself today."]),
        (["i am happy", "i feel happy", "i am great", "i feel great"],
         ["That is wonderful! I am happy for you.", "Yay! I am so glad you are happy.",
          "That is great news! I hope your day stays bright."]),
        (["i am scared", "i feel scared", "i am afraid"],
         ["It is okay. Take a slow breath. You are safe, and I am here with you.",
          "I am sorry you feel scared. Take a deep breath and think of something happy."]),
        (["i am bored", "i feel bored"],
         ["Would you like a joke or a short story? I can help!",
          "Maybe you can read a book or draw a picture. Or I can tell you a story!"]),
        (["i am angry", "i feel angry", "i am mad"],
         ["I am sorry you feel angry. Take a deep breath. It is okay to calm down slowly.",
          "It is okay to feel angry. Try to rest and breathe slowly for a moment."]),
    ]
    pairs = []
    for _ in range(n):
        prompts, replies = rng.choice(groups)
        pairs.append((rng.choice(prompts), rng.choice(replies)))
    return pairs


def make_extras(rng, n=1200):
    items = [
        (["i love you", "i like you"], ["That is very kind! I am happy to be your helper.", "Thank you! I like talking with you too."]),
        (["you are smart", "you are cool", "you are great", "good job", "well done", "you are nice"],
         ["Thank you! You are very kind.", "Thank you! I am still learning.", "That is so nice of you. Thank you!"]),
        (["nice to meet you", "i am happy to meet you"], ["Nice to meet you too! How can I help you today?"]),
        (["what is your favorite color?", "what is your favourite color?"],
         ["I like blue, the color of the sky.", "I like green, the color of grass and trees."]),
        (["what is your favorite food?", "what is your favourite food?"],
         ["I do not eat food, but pizza sounds yummy.", "I do not eat, but I think strawberries sound sweet."]),
        (["do you sleep?", "do you get tired?"], ["No, I do not sleep. I am always ready to chat."]),
        (["how old are you?", "when were you born?"], ["I am very young. I was just trained on your computer."]),
        (["where do you live?", "where are you from?"], ["I live on your computer. It is a nice and quiet home."]),
        (["do you have feelings?", "can you feel happy?"],
         ["I do not have feelings like a human, but I am happy to help you."]),
        (["you are dumb", "you are silly", "i hate you", "you are bad"],
         ["I am sorry I disappointed you. I am still a tiny model and I am learning.",
          "I am sorry. I will try to do better."]),
        (["are you there?", "hello are you there?"], ["Yes, I am here! How can I help you?", "I am here. What would you like to ask?"]),
        (["what should i do today?", "i do not know what to do."],
         ["You could read a book, draw a picture, or ask me for a story. I hope you have fun!"]),
        (["what is your purpose?", "why do you exist?"],
         ["I exist to chat with you and help with simple questions. I was built to learn how language models work."]),
    ]
    pairs = []
    for _ in range(n):
        prompts, replies = rng.choice(items)
        pairs.append((rng.choice(prompts), rng.choice(replies)))
    return pairs


# ---------------------------------------------------------------- assemble
def build_dataset(seed):
    rng = random.Random(seed)
    pairs = []
    pairs += make_greetings(rng)
    pairs += make_how_are_you(rng)
    pairs += make_identity(rng)
    pairs += make_capabilities(rng)
    pairs += make_thanks(rng)
    pairs += make_goodbye(rng)
    pairs += make_addition(rng)
    pairs += make_subtraction(rng)
    pairs += make_multiplication(rng)
    pairs += make_facts(rng)
    pairs += make_unknowns(rng)
    pairs += make_stories(rng)
    pairs += make_jokes(rng)
    pairs += make_emotions(rng)
    pairs += make_extras(rng)
    rng.shuffle(pairs)

    rows = []
    for user, assistant in pairs:
        # One example = one complete turn, ending with a blank line.
        # User prompts are lowercase to keep the patterns simple for a tiny model.
        rows.append(f"User: {user}\nAssistant: {assistant}")
    return "\n\n".join(rows) + "\n\n"


def build_val_dataset(seed=999, n=300):
    # A smaller held-out set from the same mix, with a different seed.
    rng = random.Random(seed)
    pools = [
        make_greetings(rng, 30), make_how_are_you(rng, 20), make_identity(rng, 25),
        make_capabilities(rng, 15), make_thanks(rng, 20), make_goodbye(rng, 20),
        make_addition(rng, 50), make_subtraction(rng, 35), make_multiplication(rng, 45),
        make_facts(rng, 35), make_unknowns(rng, 25), make_stories(rng, 15),
        make_jokes(rng, 12), make_emotions(rng, 20), make_extras(rng, 18),
    ]
    pairs = [pair for pool in pools for pair in pool]
    rng.shuffle(pairs)
    pairs = pairs[:n]
    return "\n\n".join(f"User: {u}\nAssistant: {a}" for u, a in pairs) + "\n\n"


def main():
    DATA_DIR.mkdir(exist_ok=True)
    train_text = build_dataset(seed=2026)
    val_text = build_val_dataset()
    TRAIN_FILE.write_text(train_text, encoding="utf-8")
    VAL_FILE.write_text(val_text, encoding="utf-8")
    n_train = train_text.count("User:")
    n_val = val_text.count("User:")
    print(f"Wrote {TRAIN_FILE.name}: {n_train:,} conversations, {len(train_text):,} characters")
    print(f"Wrote {VAL_FILE.name}: {n_val:,} conversations, {len(val_text):,} characters")
    print("\nExample conversations:\n")
    for block in train_text.strip().split("\n\n")[:4]:
        print(block)
        print()


if __name__ == "__main__":
    main()
