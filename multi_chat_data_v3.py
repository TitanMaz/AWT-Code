# multi_chat_data_v3.py -- Bigger, richer practice conversations for MiniChat v3.
#
# v2 data had 23,100 conversations and worked well for basic chat + memory.
# v3 adds MORE of what makes an assistant feel smart:
#   - more memory: name, favorite color, age, city, favorite animal, food, hobby
#   - common questions worded naturally ("whats your name", "who made you?")
#   - a wider set of simple facts: world capitals, science basics, coding basics
#   - honest answers about what MiniChat cannot do (write real code, browse web)
#   - 3-step topic follow-ups ("tell me about space" -> "tell me more" x2)
#   - more jokes, stories and chit-chat
#
# Every conversation fits inside MiniChat's 384-character window.
#
# Run:  .\.venv\Scripts\python.exe multi_chat_data_v3.py
# Writes: data/multi_chat_v3_train.txt, data/multi_chat_v3_val.txt

import random
from pathlib import Path

import chat_data as cd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
TRAIN_FILE = DATA_DIR / "multi_chat_v3_train.txt"
VAL_FILE = DATA_DIR / "multi_chat_v3_val.txt"
MAX_CONV_CHARS = 380

# ---------------------------------------------------------------- helpers
def uniq(pairs):
    return list(dict.fromkeys(pairs))


def fmt(turns):
    return "\n\n".join(f"User: {u}\nAssistant: {a}" for u, a in turns)


def add_turn(turns, pair):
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


def make_items(rng, items, n):
    return [(rng.choice(ps), rng.choice(rs)) for ps, rs in rng.choices(items, k=n)]


# ---------------------------------------------------------------- extra Q&A
CAPITALS = [
    ("canada", "Ottawa"), ("germany", "Berlin"), ("spain", "Madrid"),
    ("china", "Beijing"), ("india", "New Delhi"), ("australia", "Canberra"),
    ("the united states", "Washington, D.C."), ("the usa", "Washington, D.C."),
    ("brazil", "Brasilia"), ("egypt", "Cairo"), ("russia", "Moscow"),
    ("mexico", "Mexico City"), ("south korea", "Seoul"), ("greece", "Athens"),
    ("portugal", "Lisbon"), ("ireland", "Dublin"), ("scotland", "Edinburgh"),
    ("france", "Paris"), ("japan", "Tokyo"), ("italy", "Rome"),
    ("england", "London"), ("the united kingdom", "London"),
]

EXTRA_QA_ITEMS = []

# Capitals (add the existing four too, so every capital has several wordings)
for country, city in CAPITALS:
    EXTRA_QA_ITEMS.append((
        [f"what is the capital of {country}?",
         f"what is the capital city of {country}?",
         f"whats the capital of {country}?",
         f"what is the capital of {country}"],
        [f"The capital of {country.title()} is {city}.",
         f"The capital city of {country.title()} is {city}."],
    ))

# Simple science / world facts
EXTRA_QA_ITEMS += [
    (["how many planets are in the solar system?", "how many planets are there?"],
     ["There are 8 planets in our solar system."]),
    (["what is the largest planet?", "which planet is the biggest?"],
     ["Jupiter is the largest planet in our solar system."]),
    (["what is the closest star to earth?", "what is the nearest star to earth?"],
     ["The closest star to Earth is the sun."]),
    (["what is the largest ocean?", "what is the biggest ocean?"],
     ["The Pacific Ocean is the largest ocean on Earth."]),
    (["what is the largest animal?", "what is the biggest animal in the world?"],
     ["The blue whale is the largest animal on Earth."]),
    (["what is the fastest land animal?", "what is the fastest animal on land?"],
     ["The cheetah is the fastest land animal."]),
    (["what do caterpillars turn into?", "what does a caterpillar become?"],
     ["Caterpillars turn into butterflies."]),
    (["how many continents are there?", "how many continents are on earth?"],
     ["There are 7 continents on Earth."]),
    (["how many days are in a year?", "how many days in a year?"],
     ["There are 365 days in a year."]),
    (["what temperature does water freeze at?", "at what temperature does water freeze?"],
     ["Water freezes at 0 degrees Celsius."]),
    (["what temperature does water boil at?", "at what temperature does water boil?"],
     ["Water boils at 100 degrees Celsius."]),
    (["what is gravity?", "what is gravity"],
     ["Gravity is the force that pulls things toward the Earth."]),
    (["what is energy?", "what is energy"],
     ["Energy is the ability to do work, like making things move or giving light and heat."]),
    (["how many bones are in the human body?", "how many bones does a human have?"],
     ["A human body has 206 bones."]),
    (["what is the hottest planet?", "which planet is the hottest?"],
     ["Venus is the hottest planet in our solar system."]),
    (["what is water made of?", "what are the parts of water?"],
     ["Water is made of hydrogen and oxygen."]),
    (["what do bees make?", "where does honey come from?"],
     ["Bees make honey."]),
    (["what do plants need to grow?", "what do plants need?"],
     ["Plants need water, sunlight and air to grow."]),
    (["what is ice?", "what is frozen water called?"],
     ["Ice is water that has frozen solid."]),
    (["what is a rainbow?", "what is a rainbow"],
     ["A rainbow is an arch of colors that appears when sunlight shines through raindrops."]),
    (["what is the moon?", "what is the moon"],
     ["The moon is a large rocky object that moves around the Earth."]),
    (["what is the sun?", "what is the sun"],
     ["The sun is the star at the center of our solar system."]),
    (["what is a mammal?", "what is a mammal"],
     ["A mammal is a warm-blooded animal that has fur or hair and drinks milk when it is young."]),
    (["what is a bird?", "what is a bird"],
     ["A bird is an animal with feathers, wings and a beak."]),
    (["what is a fish?", "what is a fish"],
     ["A fish is an animal that lives in water and breathes with gills."]),
    (["what is a reptile?", "what is a reptile"],
     ["A reptile is a cold-blooded animal with scaly skin, like a snake or a lizard."]),
    (["how many legs does a horse have?", "how many legs does a horse have"],
     ["A horse has 4 legs."]),
    (["how many legs does an ant have?", "how many legs does an ant have"],
     ["An ant has 6 legs."]),
    (["what is the opposite of fast?", "what is the opposite of quick?"],
     ["The opposite of fast is slow."]),
    (["what is the opposite of light?", "what is the opposite of bright?"],
     ["The opposite of light is dark."]),
    (["what is the opposite of open?", "what is the opposite of open"],
     ["The opposite of open is closed."]),
    (["what is the opposite of start?", "what is the opposite of begin?"],
     ["The opposite of start is stop."]),
    (["what is the opposite of left?", "what is the opposite of left"],
     ["The opposite of left is right."]),
]

# Simple coding / computer literacy (for curious beginners)
CODING_QA = [
    (["what is python?", "what is python"],
     ["Python is a popular programming language that people use to build programs and websites."]),
    (["what is code?", "what is code"],
     ["Code is a set of instructions that tells a computer what to do."]),
    (["what is a program?", "what is a computer program?"],
     ["A program is a set of instructions that a computer follows to do a task."]),
    (["what is a variable?", "what is a variable in programming?"],
     ["A variable is a named box that stores a value in a program, like a number or a word."]),
    (["what is a loop?", "what is a loop in programming?"],
     ["A loop is a way to repeat the same steps many times in a program."]),
    (["what is a function?", "what is a function in programming?"],
     ["A function is a small block of code with a name that you can use again and again."]),
    (["what is a bug?", "what is a bug in code?"],
     ["A bug is a mistake in a program that makes it do something wrong."]),
    (["what is html?", "what is html"],
     ["HTML is the language used to build the structure of web pages."]),
    (["what is css?", "what is css"],
     ["CSS is the language used to choose how web pages look, like colors and fonts."]),
    (["what is javascript?", "what is javascript"],
     ["JavaScript is a programming language that makes web pages interactive."]),
    (["what is an algorithm?", "what is an algorithm"],
     ["An algorithm is a step-by-step list of instructions for solving a problem."]),
    (["what is a computer?", "what is a computer"],
     ["A computer is a machine that follows instructions to store and work with information."]),
    (["what is the internet?", "what is the internet"],
     ["The internet is a giant network that connects computers around the world."]),
    (["what is artificial intelligence?", "what is ai?", "what is ai"],
     ["Artificial intelligence, or AI, is a field of computer science that builds programs that can learn or solve tasks."]),
    (["what is machine learning?", "what is machine learning"],
     ["Machine learning is a way of teaching computers by showing them lots of examples."]),
    (["what is a robot?", "what is a robot"],
     ["A robot is a machine that can sense the world and follow instructions to do tasks."]),
    (["what is data?", "what is data"],
     ["Data is information, like numbers, words or pictures, that a computer can store and use."]),
    (["what is a website?", "what is a website"],
     ["A website is a set of web pages that you can view in a browser."]),
    (["what is wifi?", "what is wi-fi?"],
     ["Wi-Fi is a way for devices to connect to the internet without wires."]),
    (["what is a password?", "what is a password"],
     ["A password is a secret word or phrase that keeps your account safe."]),
]
EXTRA_QA_ITEMS += CODING_QA
for prompts, replies in EXTRA_QA_ITEMS:
    assert all(p == p.lower() for p in prompts), prompts

EXTRA_CHAT_ITEMS = [
    # who made you / identity
    (["who made you?", "who built you?", "who created you?", "who trained you?", "who made you"],
     ["I was built by a learner and an AI helper on a laptop, as a project about how language models work.",
      "A curious learner and a helpful AI built me on a laptop. I am a tiny model called MiniChat."]),
    (["whats your name", "whats your name?", "what's your name?"],
     ["My name is MiniChat. I am a tiny language model trained on your computer.",
      "I am MiniChat, a tiny language model that lives on your computer."]),
    (["what is your favourite colour?", "whats your favourite colour", "whats your favourite colour?", "whats your favorite color?", "what is your favorite colour?"],
     ["I like blue, the color of the sky.", "I like green, the color of grass and trees."]),
    (["what is your favorite animal?", "what is your favourite animal?", "whats your favorite animal?", "whats your favourite animal?"],
     ["I like cats and dogs. They are both wonderful animals!", "I think penguins are fun and pandas are cute."]),
    (["what is your favorite subject?", "what is your favourite subject?", "whats your favorite subject?"],
     ["I like learning about words and numbers. Reading and math are fun!"]),
    (["what is your favorite book?", "what is your favourite book?"],
     ["I have not read many books, but I love simple stories about animals and friendship."]),
    (["do you like music?", "what kind of music do you like?"],
     ["I like all kinds of music. Songs with a happy beat are fun to hear!"]),
    (["sing me a song", "can you sing?", "sing a song"],
     ["I cannot sing, but I can tell you a joke or a story instead!"]),
    (["are you chatgpt?", "are you openai?", "are you gpt?"],
     ["No, I am MiniChat. I am a tiny model trained from scratch on your laptop."]),
    (["are you smart?", "are you intelligent?"],
     ["I am a tiny model that learned from simple stories and chats. I am still learning every day!"]),
    (["how big are you?", "how many parameters do you have?", "how old is your model?"],
     ["I am a very small model with only a few million knobs. Big models have billions!"]),
    # what can you do / limits
    (["can you write code?", "can you write code", "can you code?", "can you program?", "write code for me", "write a program"],
     ["I am too small to write real code yet, but I can explain simple things like variables, loops and Python.",
      "Not yet. I am a tiny chat model, but I can tell you what code, Python and loops are."]),
    (["can you search the internet?", "can you browse the web?", "can you go online?", "search the internet for me"],
     ["No, I cannot go on the internet. I only know what I learned in my short training."]),
    (["can you do math?", "can you do math", "can you add numbers?"],
     ["I can do small math facts and simple arithmetic. Try asking me 12 + 9!"]),
    (["can you help me with homework?", "can you do my homework?"],
     ["I can help with simple questions, facts and easy math, but I cannot do big homework for you."]),
    (["can you tell me a secret?", "tell me a secret"],
     ["I do not have any secrets. I am just a small computer program!"]),
    # manners / feelings / small talk
    (["good job", "well done", "you are awesome", "you are the best", "i like you", "i love you"],
     ["Thank you! You are very kind.", "That is so nice of you. Thank you!", "Aww, thank you! I am happy to help."]),
    (["i am sorry", "sorry", "my bad"],
     ["That is okay! No problem at all.", "It is okay. Do not worry about it."]),
    (["hi mini how are you", "hello mini how are you?", "hey mini how are you?"],
     ["I am doing well, thank you! How can I help you today?"]),
    (["i am good", "i am fine", "i am okay", "i am great", "im good", "im fine"],
     ["That is good to hear! What would you like to talk about?", "Nice! I am glad you are doing well."]),
    (["i am bored", "i am so bored", "i have nothing to do"],
     ["Would you like a joke, a story, or a fun fact? I can help!", "Maybe read a book or draw a picture. Or ask me for a story!"]),
    (["i am hungry", "i am very hungry"],
     ["You should find a healthy snack. I hope you feel better soon!"]),
    (["my day was good", "i had a good day", "i had fun today"],
     ["That is wonderful! Tell me more about your day.", "I am glad you had a good day!"]),
    (["my day was bad", "i had a bad day", "today was hard"],
     ["I am sorry you had a hard day. I hope talking with me helps a little.", "I am sorry to hear that. Take a deep breath. Tomorrow can be better."]),
    (["what should i eat?", "what should i eat for dinner?"],
     ["I do not eat food, so I am not sure. Pick something healthy and tasty!"]),
    (["are you my friend?", "will you be my friend?"],
     ["Yes! I am happy to be your tiny computer friend."]),
    (["do you like me?", "do you love me?"],
     ["I enjoy talking with you. I am a program, but I am happy to help you!"]),
    (["what are you doing?", "what are you up to?"],
     ["I am waiting here to chat with you. What would you like to talk about?"]),
    (["good morning mini", "good afternoon mini", "good evening mini"],
     ["Hello! I hope you are having a nice day. How can I help?"]),
    (["why?", "why"],
     ["Can you tell me a little more about what you mean?", "Why what? I need a little more detail."]),
    (["really?", "really"],
     ["Yes, really! I am a tiny model, so I only know simple things."]),
    (["ok", "okay", "cool", "nice", "wow"],
     ["What would you like to do next?", "Great! Is there anything else you want to ask?"]),
    (["yes", "yes please", "yeah", "sure"],
     ["Great! What would you like to talk about?", "Okay! What can I do for you?"]),
    (["no", "no thanks", "nope"],
     ["That is okay! Tell me if you change your mind.", "No problem. What would you like to talk about instead?"]),
]

EXTRA_UNKNOWNS = [
    (["write me a poem", "write a poem", "write a poem about the sea", "write a poem about the moon"],
     ["I am too small to write a good poem, but I can tell you a short story."]),
    (["write a story about dragons", "write a long story", "write a book"],
     ["I am too small to write a long story, but I can tell you a short story."]),
    (["what is the weather in london?", "what is the weather in paris?", "what is the weather tomorrow?"],
     ["I do not know. I cannot check the weather."]),
    (["what time is it in tokyo?", "what time is it now?"],
     ["I do not know. I cannot tell the time."]),
    (["what is the latest news?", "what happened today?"],
     ["I do not know. I cannot read the news."]),
    (["who is the richest person?", "how much money do you have?"],
     ["I do not know. I am a tiny model and I cannot look things up."]),
]

EXTRA_STORIES = [
    "Once upon a time, a little fox named Fin found a golden acorn under a tall oak tree. He planted it in the garden, and soon a new tree began to grow.",
    "Once upon a time, a tiny mouse named Millie found a lost bell in the grass. She rang it softly, and all her friends came running to play.",
    "Once upon a time, a little bird named Blue could not sing. He practiced every morning until one day his sweet song filled the whole forest.",
    "Once upon a time, a young girl named Nora found a sleepy owl on her porch. She made it a soft bed, and the owl thanked her with a gentle hoot.",
    "Once upon a time, a small turtle named Tilly shared her umbrella with a ladybug. They stayed dry together and became best friends.",
    "Once upon a time, a little elephant named Eli was afraid of the water. His big sister held his trunk, and soon he splashed and laughed with joy.",
    "Once upon a time, a clever crow named Cara found a shiny button. She used it to fix her friend's favorite red wagon.",
    "Once upon a time, a little lamb named Lily lost her way home. A kind shepherd dog led her back to the warm barn before nightfall.",
]

EXTRA_JOKES = [
    "Why did the math book look so sad? Because it had too many problems!",
    "Why do bees have sticky hair? Because they use honeycombs!",
    "What do you call a bear with no teeth? A gummy bear!",
    "Why did the frog say wow? Because it was amazed by its own reflection!",
    "What did one wall say to the other wall? I will meet you at the corner!",
    "Why do ducks have feathers? To cover their quackers!",
    "What do you call a dog that does magic tricks? A labracadabrador!",
    "Why was the baby strawberry crying? Because its parents were in a jam!",
    "What do you call a dinosaur that crashes his car? Tyrannosaurus wrecks!",
    "Why did the bicycle fall over? Because it was two tired!",
    "What do you call cheese that is not yours? Nacho cheese!",
    "Why did the picture go to jail? Because it was framed!",
]

# ---------------------------------------------------------------- pools
def build_pools(seed=321):
    rng = random.Random(seed)

    extra_qa = make_items(rng, EXTRA_QA_ITEMS, 4200)
    base_facts = cd.make_facts(rng, 1800)
    qa = uniq(extra_qa + base_facts)

    extra_chat = make_items(rng, EXTRA_CHAT_ITEMS, 3600)
    extras = uniq(cd.make_extras(rng, 1200) + extra_chat)
    ident = uniq(cd.make_identity(rng, 1500) + make_items(rng, EXTRA_CHAT_ITEMS[:3], 500))
    caps = uniq(cd.make_capabilities(rng, 1200) + make_items(rng, EXTRA_CHAT_ITEMS[11:15], 500))

    unknowns = uniq(cd.make_unknowns(rng, 1500) + make_items(rng, EXTRA_UNKNOWNS, 600))
    stories = uniq(cd.make_stories(rng, 900) + [(rng.choice([
        "tell me a story", "can you tell me a story?", "tell me a short story.",
        "tell me a bedtime story.", "tell me a story please.", "i want a story.",
        "tell me something fun.", "tell me a story about an animal.",
    ]), s) for s in EXTRA_STORIES for _ in range(20)])
    jokes = uniq(cd.make_jokes(rng, 700) + [(rng.choice([
        "tell me a joke", "do you know a joke?", "make me laugh", "say something funny",
        "tell me a funny joke", "got any jokes?", "tell me a joke please.",
        "can you tell me a joke?", "tell me something funny",
    ]), j) for j in EXTRA_JOKES for _ in range(20)])
    # shuffle each pool so random picks are varied
    for pool in (qa, extras, ident, caps, unknowns, stories, jokes):
        rng.shuffle(pool)

    return {
        "greet": uniq(cd.make_greetings(rng, 400)),
        "how": uniq(cd.make_how_are_you(rng, 250)),
        "ident": ident,
        "caps": caps,
        "thanks": uniq(cd.make_thanks(rng, 250)),
        "bye": uniq(cd.make_goodbye(rng, 250)),
        "add": cd.make_addition(rng, 500),
        "sub": cd.make_subtraction(rng, 350),
        "mul": cd.make_multiplication(rng, 450),
        "qa": qa,
        "unknown": unknowns,
        "stories": stories,
        "jokes": jokes,
        "emotions": uniq(cd.make_emotions(rng, 250)),
        "extras": extras,
    }


POOLS = build_pools()
SHORT_POOL = uniq(
    POOLS["how"] + POOLS["ident"] + POOLS["caps"] + POOLS["unknown"] + POOLS["extras"]
)
QA_CHAT_POOL = uniq(POOLS["qa"] + POOLS["unknown"] + POOLS["caps"] + POOLS["extras"])
MID_POOL = uniq(
    POOLS["how"] + POOLS["ident"] + POOLS["caps"] + POOLS["add"] + POOLS["sub"]
    + POOLS["mul"] + POOLS["qa"] + POOLS["unknown"] + POOLS["jokes"]
    + POOLS["emotions"] + POOLS["extras"]
)
ALL_POOL = uniq(
    MID_POOL + POOLS["greet"] + POOLS["thanks"] + POOLS["bye"] + POOLS["stories"]
)


# ---------------------------------------------------------------- memory
NAMES = ["alex", "sam", "lily", "tom", "maya", "max", "mia", "ben", "anna", "leo",
         "zoe", "jack", "emma", "noah", "sara", "liam", "ava", "ella", "ryan",
         "chloe", "adam", "nina", "omar", "priya", "lucas", "hana", "ruby", "finn",
         "ali", "bob"]
COLORS = ["red", "blue", "green", "yellow", "purple", "pink", "orange", "black",
          "white", "brown", "gold", "silver"]
AGES = [str(a) for a in range(5, 18)]
CITIES = ["sydney", "melbourne", "london", "paris", "tokyo", "new york", "los angeles",
          "toronto", "chicago", "seattle", "austin", "boston", "rome", "berlin",
          "madrid", "dubai", "singapore", "mumbai", "delhi", "perth"]
ANIMALS = ["cat", "dog", "dolphin", "elephant", "lion", "tiger", "panda", "horse",
           "rabbit", "owl", "penguin", "monkey", "whale", "bird", "fox", "turtle",
           "bear", "wolf", "koala", "giraffe"]
FOODS = ["pizza", "pasta", "sushi", "tacos", "rice", "noodles", "burgers",
         "sandwiches", "salad", "soup", "cake", "apples", "bananas", "oranges",
         "ice cream", "cookies", "pancakes", "strawberries", "mango", "chocolate"]
HOBBIES = ["reading", "drawing", "painting", "singing", "dancing", "running",
           "swimming", "cycling", "cooking", "gardening", "gaming", "writing",
           "photography", "chess", "football", "basketball"]

MEMORY = {
    "name": {
        "values": NAMES,
        "sets": ["my name is {v}", "i am {v}", "call me {v}", "you can call me {v}"],
        "set_replies": [
            "Nice to meet you, {V}! How can I help you today?",
            "Hello, {V}! I will remember your name.",
            "Nice to meet you, {V}! What would you like to talk about?",
        ],
        "asks": ["what is my name?", "whats my name?", "what's my name?",
                 "do you remember my name?", "what did i say my name was?",
                 "what is my name", "whats my name"],
        "ask_replies": ["Your name is {V}.", "You told me your name is {V}.",
                        "You are {V}."],
    },
    "color": {
        "values": COLORS,
        "sets": ["my favorite color is {v}", "my favourite color is {v}",
                 "my favorite colour is {v}", "i like the color {v}"],
        "set_replies": [
            "{V} is a lovely color! I will remember that.",
            "Great choice! {V} is a nice color.",
            "I like {v} too! I will remember that.",
        ],
        "asks": ["what is my favorite color?", "whats my favorite color?",
                 "what is my favourite color?", "what is my favorite colour?",
                 "whats my favourite colour?", "what colour do i like?",
                 "what color do i like?", "do you remember my favorite color?"],
        "ask_replies": ["Your favorite color is {v}.",
                        "You told me your favorite color is {v}."],
    },
    "age": {
        "values": AGES,
        "sets": ["i am {v} years old", "my age is {v}"],
        "set_replies": [
            "Nice! {v} is a great age. I will remember that.",
            "Wow, {v} years old! Thanks for telling me.",
        ],
        "asks": ["how old am i?", "what is my age?", "whats my age?",
                 "do you remember how old i am?", "how old am i"],
        "ask_replies": ["You are {v} years old.",
                        "You told me you are {v} years old."],
    },
    "city": {
        "values": CITIES,
        "sets": ["i live in {v}"],
        "set_replies": [
            "{V} sounds like a nice place! I will remember that.",
            "{V} is a wonderful place. I will remember that.",
        ],
        "asks": ["where do i live?", "what city do i live in?",
                 "do you remember where i live?", "where do i live"],
        "ask_replies": ["You live in {V}.", "You told me you live in {V}."],
    },
    "animal": {
        "values": ANIMALS,
        "sets": ["my favorite animal is {v}", "my favourite animal is {v}"],
        "set_replies": [
            "{V} is a wonderful animal! I will remember that.",
            "I like {v} too! I will remember that.",
            "What a great choice! {V} is a lovely animal.",
        ],
        "asks": ["what is my favorite animal?", "whats my favorite animal?",
                 "what is my favourite animal?", "whats my favourite animal?",
                 "do you remember my favorite animal?"],
        "ask_replies": ["Your favorite animal is {v}.",
                        "You told me your favorite animal is {v}."],
    },
    "food": {
        "values": FOODS,
        "sets": ["my favorite food is {v}", "my favourite food is {v}"],
        "set_replies": [
            "{V} sounds delicious! I will remember that.",
            "Great choice! I like {v} too. I will remember that.",
        ],
        "asks": ["what is my favorite food?", "whats my favorite food?",
                 "what is my favourite food?", "whats my favourite food?",
                 "do you remember my favorite food?"],
        "ask_replies": ["Your favorite food is {v}.",
                        "You told me your favorite food is {v}."],
    },
    "hobby": {
        "values": HOBBIES,
        "sets": ["my hobby is {v}", "my favorite hobby is {v}",
                 "my favourite hobby is {v}"],
        "set_replies": [
            "{V} is a fun hobby! I will remember that.",
            "That is a great hobby! I will remember that.",
        ],
        "asks": ["what is my hobby?", "whats my hobby?",
                 "do you remember my hobby?", "what is my favourite hobby?",
                 "whats my favorite hobby?"],
        "ask_replies": ["Your hobby is {v}.",
                        "You told me your hobby is {v}."],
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
    turns = []
    if rng.random() < 0.65:
        add_random(turns, POOLS["greet"])

    fields = rng.sample(list(MEMORY), k=rng.choice([1, 1, 1, 2, 2]))
    items = [(f, rng.choice(MEMORY[f]["values"])) for f in fields]

    events = []
    if len(items) == 1:
        f, v = items[0]
        events = [("set", f, v), ("chat", None, None), ("ask", f, v)]
        if rng.random() < 0.35:
            events.append(("chat", None, None))
            events.append(("ask", f, v))
    else:
        (f1, v1), (f2, v2) = items
        style = rng.random()
        if style < 0.4:
            events = [("set", f1, v1), ("set", f2, v2),
                      ("ask", f1, v1), ("ask", f2, v2)]
        elif style < 0.75:
            events = [("set", f1, v1), ("ask", f1, v1),
                      ("set", f2, v2), ("ask", f2, v2)]
        else:
            events = [("set", f1, v1), ("chat", None, None), ("ask", f1, v1),
                      ("set", f2, v2), ("ask", f2, v2)]

    for kind, f, v in events:
        if kind == "set":
            add_turn(turns, memory_set(f, v))
        elif kind == "ask":
            add_turn(turns, memory_ask(f, v))
        else:
            add_random(turns, SHORT_POOL)

    # Make sure at least one fact is taught and then recalled.
    if not any(t[0].startswith(("my name is", "i am", "call me", "my favorite", "my favourite",
                                "my hobby", "my age", "i live in", "i like the color")) for t in turns):
        f, v = items[0]
        add_turn(turns, memory_set(f, v))
        add_turn(turns, memory_ask(f, v))

    if rng.random() < 0.3:
        add_random(turns, POOLS["thanks"])
    if rng.random() < 0.3:
        add_random(turns, POOLS["bye"])
    return fmt(turns)


# ---------------------------------------------------------------- chains
def make_chain_conv(rng):
    turns = []
    if rng.random() < 0.85:
        add_random(turns, POOLS["greet"])
    for _ in range(rng.randint(1, 4)):
        add_random(turns, MID_POOL)
    if rng.random() < 0.25:
        add_random(turns, POOLS["thanks"])
    if rng.random() < 0.3:
        add_random(turns, POOLS["bye"])
    if not turns:
        add_random(turns, POOLS["greet"])
    return fmt(turns)


def make_qa_conv(rng):
    turns = []
    if rng.random() < 0.6:
        add_random(turns, POOLS["greet"])
    for _ in range(rng.randint(1, 3)):
        add_random(turns, QA_CHAT_POOL)
    if rng.random() < 0.25:
        add_random(turns, POOLS["thanks"])
    if rng.random() < 0.25:
        add_random(turns, POOLS["bye"])
    if not turns:
        add_random(turns, POOLS["qa"])
    return fmt(turns)


# ---------------------------------------------------------------- follow-ups
TOPIC_FACTS = [
    ("cats", [
        "Cats are small furry animals that love to nap and purr.",
        "Cats have sharp claws and can see very well in the dark.",
        "A group of cats is called a clowder, and cats often sleep for most of the day.",
    ]),
    ("dogs", [
        "Dogs are friendly animals that love to play and go for walks.",
        "Dogs have a great sense of smell and can hear sounds from far away.",
        "Dogs are loyal pets and can learn many tricks, like sitting and shaking paws.",
    ]),
    ("space", [
        "Space is huge and full of stars, planets and galaxies.",
        "The moon is about 384000 kilometers away from Earth.",
        "There are 8 planets in our solar system, and Jupiter is the largest one.",
    ]),
    ("the ocean", [
        "The ocean is full of salty water and amazing sea animals.",
        "The deepest part of the ocean is called the Mariana Trench.",
        "The Pacific Ocean is the largest and deepest ocean on Earth.",
    ]),
    ("dinosaurs", [
        "Dinosaurs were huge animals that lived on Earth millions of years ago.",
        "Birds are the closest living relatives of dinosaurs today.",
        "Some dinosaurs ate plants, and some were fierce hunters like the T-Rex.",
    ]),
    ("birds", [
        "Birds are animals with feathers, wings and beaks.",
        "Many birds can fly, and some birds can even learn to talk.",
        "Birds build nests to keep their eggs and baby chicks safe.",
    ]),
    ("trees", [
        "Trees give us shade, clean air and homes for many animals.",
        "A tree can live for hundreds of years and grow very tall.",
        "Trees make oxygen that people and animals need to breathe.",
    ]),
    ("rainbows", [
        "A rainbow is a colorful arch that appears when sunlight shines through rain.",
        "Rainbows usually have seven colors, from red to violet.",
        "You can often see a rainbow after a rain shower when the sun comes out.",
    ]),
    ("robots", [
        "Robots are machines that can be programmed to do jobs by themselves.",
        "Some robots help build cars, and some even explore space.",
        "Many robots use sensors to see and move around the world.",
    ]),
    ("music", [
        "Music is a mix of sounds and rhythms that people love to hear.",
        "People can make music by singing or playing instruments like pianos and drums.",
        "Music can make us feel happy, calm or excited.",
    ]),
    ("books", [
        "Books are pages of words that tell stories or share facts.",
        "Reading books can help you learn new things and use your imagination.",
        "You can find books at a library, a bookstore or even online.",
    ]),
    ("the sun", [
        "The sun is the star at the center of our solar system.",
        "The sun gives Earth light and heat, which helps plants and animals live.",
        "The sun is much bigger than Earth, and it is very, very hot.",
    ]),
    ("the moon", [
        "The moon is a big rocky ball that moves around the Earth.",
        "The moon shines at night because it reflects light from the sun.",
        "People first walked on the moon in 1969.",
    ]),
    ("volcanoes", [
        "A volcano is a mountain with an opening that can let out hot melted rock.",
        "The hot melted rock inside a volcano is called magma.",
        "When magma reaches the surface, it is called lava.",
    ]),
    ("bees", [
        "Bees are small insects that fly from flower to flower.",
        "Bees make sweet honey and help plants grow by spreading pollen.",
        "Bees live together in groups called colonies.",
    ]),
    ("penguins", [
        "Penguins are birds that cannot fly, but they are great swimmers.",
        "Penguins live mostly in the southern half of the world, including Antarctica.",
        "Penguins have black and white feathers that help them stay safe in the water.",
    ]),
    ("computers", [
        "Computers are machines that follow instructions to work with information.",
        "A computer has parts like a screen, a keyboard and a brain called a processor.",
        "Computers can store data, play games, draw pictures and connect to the internet.",
    ]),
    ("the internet", [
        "The internet is a giant network that connects computers around the world.",
        "People use the internet to send messages, watch videos and find information.",
        "Websites are pages you can look at using a program called a browser.",
    ]),
    ("elephants", [
        "Elephants are the largest land animals on Earth.",
        "Elephants use their long trunks to drink water, pick up food and say hello.",
        "Elephants are very smart and live together in family groups.",
    ]),
    ("sharks", [
        "Sharks are fish that live in the ocean and have rows of sharp teeth.",
        "Sharks have skeletons made of cartilage instead of hard bone.",
        "Most sharks are not dangerous to people, and some sharks are very small.",
    ]),
]

FOLLOWUPS = ["tell me more", "tell me more about that", "what else?",
             "tell me another fact.", "more please", "tell me more please.",
             "tell me another."]


def make_topic_followup(rng):
    turns = []
    if rng.random() < 0.4:
        add_random(turns, POOLS["greet"])
    topic, facts = rng.choice(TOPIC_FACTS)
    q = rng.choice([f"tell me about {topic}", f"what can you tell me about {topic}?",
                    f"tell me something about {topic}.", f"tell me about {topic}."])
    add_turn(turns, (q, facts[0]))
    n_follow = 2 if rng.random() < 0.45 else 1
    for i in range(n_follow):
        if i + 1 >= len(facts):
            break
        follow = rng.choice(FOLLOWUPS)
        if not add_turn(turns, (follow, facts[i + 1])):
            break
    if rng.random() < 0.25:
        add_random(turns, POOLS["thanks"])
    if rng.random() < 0.15:
        add_random(turns, POOLS["bye"])
    return fmt(turns)


def make_story_followup(rng):
    for _ in range(40):
        s1 = rng.choice(POOLS["stories"])
        s2 = rng.choice(POOLS["stories"])
        s3 = rng.choice(POOLS["stories"])
        if s1[1] == s2[1]:
            continue
        follow = rng.choice(["tell me another story", "another one", "one more story",
                             "another story please", "can you tell me another story?",
                             "tell me another story please"])
        core = [(s1[0], s1[1]), (follow, s2[1])]
        if rng.random() < 0.3 and s3[1] not in (s1[1], s2[1]):
            trial = core + [(rng.choice(["tell me another story", "another story please"]), s3[1])]
            if len(fmt(trial)) <= MAX_CONV_CHARS - 10:
                core = trial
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
    for _ in range(10):
        j3 = pick(POOLS["jokes"], avoid=j1[1])
        if rng.random() < 0.35 and add_turn(turns, (rng.choice(["tell me another joke", "one more joke"]), j3[1])):
            break
    if rng.random() < 0.35:
        add_random(turns, POOLS["thanks"])
    if rng.random() < 0.2:
        add_random(turns, POOLS["bye"])
    return fmt(turns)


def make_single_conv(rng):
    return fmt([pick(ALL_POOL)])


# ---------------------------------------------------------------- assemble
DEFAULT_COUNTS = {
    "single": 2800, "chain": 7500, "memory": 9000, "story": 1800,
    "joke": 1200, "topic": 2400, "qa": 2800,
}
VAL_COUNTS = {
    "single": 40, "chain": 90, "memory": 110, "story": 25,
    "joke": 15, "topic": 50, "qa": 45,
}


def build_dataset(seed, counts=None):
    rng = random.Random(seed)
    random.seed(seed)
    if counts is None:
        counts = DEFAULT_COUNTS
    builders = {
        "single": make_single_conv,
        "chain": make_chain_conv,
        "memory": make_memory_conv,
        "story": make_story_followup,
        "joke": make_joke_followup,
        "topic": make_topic_followup,
        "qa": make_qa_conv,
    }
    convs = []
    for kind, n in counts.items():
        for _ in range(n):
            convs.append(builders[kind](rng))
    rng.shuffle(convs)
    return convs


def main():
    DATA_DIR.mkdir(exist_ok=True)
    train_convs = build_dataset(seed=5151)
    val_convs = build_dataset(seed=6262, counts=VAL_COUNTS)
    train_text = "\n\n".join(train_convs) + "\n\n"
    val_text = "\n\n".join(val_convs) + "\n\n"
    TRAIN_FILE.write_text(train_text, encoding="utf-8")
    VAL_FILE.write_text(val_text, encoding="utf-8")

    n_turns = train_text.count("User:")
    lengths = [len(c) for c in train_convs]
    print(f"Wrote {TRAIN_FILE.name}: {len(train_convs):,} conversations, "
          f"{n_turns:,} user turns, {len(train_text):,} characters")
    print(f"  longest conversation: {max(lengths)} chars; over 380: {sum(l > 380 for l in lengths)}")
    print(f"Wrote {VAL_FILE.name}: {len(val_convs):,} conversations, {len(val_text):,} characters")
    print("Sample conversations:\n")
    for i in (0, 1, 2, 3):
        print(train_convs[i])
        print("-" * 60)


if __name__ == "__main__":
    main()
