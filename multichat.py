# multichat.py -- The conversation engine for MiniChat (v3, with v2 fallback).
#
# A plain language model only sees the text you give it right now. To hold a
# real conversation we must feed it the RECENT HISTORY every time:
#
#   User: my name is alex
#   Assistant: Nice to meet you, Alex! How can I help you today?
#
#   User: what is my name?
#   Assistant:
#
# The model then continues the transcript. We cut its reply at the first
# newline, save that reply into the history, and repeat. If the history gets
# too long for the model's 384-character window, we drop the oldest turns
# (whole turns only, so every reply still has its matching question).
#
# Around the tiny model sit two small TOOLS (the same idea real assistants use):
#   - a memory notebook: remembers name, favorite color, age, city, favorite
#     animal, favorite food and hobby, even for names the model never saw
#   - a calculator: answers arithmetic of any size exactly (see calculator.py)
# Everything else is written by the neural network itself.

import re
from pathlib import Path

import torch

from calculator import arithmetic_reply
from minigpt import GPTConfig, MiniGPT

HERE = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    HERE / "minichat3.pt" if (HERE / "minichat3.pt").exists() else HERE / "minichat2.pt"
)

# Words that should not be mistaken for a name in "i am ..." sentences.
NOT_A_NAME = {
    "sad", "happy", "tired", "hungry", "bored", "fine", "good", "great", "ok",
    "okay", "sorry", "back", "here", "ready", "confused", "angry", "scared",
    "sick", "busy", "done", "a", "an", "the", "not", "so", "very", "feeling",
    "cold", "hot", "sleepy", "excited", "proud", "lonely", "nervous", "calm",
    "well", "bad", "better", "best", "old", "young", "new", "just", "still",
}
STOP_WORDS = re.compile(
    r"\b(?:and|but|please|thanks|thank|what|whats|who|where|how|when|why)\b"
)
BLANK_REPLIES = {
    "name": "You have not told me your name yet. Say 'my name is ...' and I will remember it.",
    "color": "You have not told me your favorite color yet. Say 'my favorite color is ...'.",
    "age": "You have not told me your age yet. Say 'i am ... years old' and I will remember it.",
    "city": "You have not told me where you live yet. Say 'i live in ...' and I will remember it.",
    "animal": "You have not told me your favorite animal yet. Say 'my favorite animal is ...'.",
    "food": "You have not told me your favorite food yet. Say 'my favorite food is ...'.",
    "hobby": "You have not told me your hobby yet. Say 'my hobby is ...'.",
}
ASK_WORDS = re.compile(
    r"\b(?:what|whats|which|remem\w*|know|did i say|did i tell you|tell me)\b"
)


def _take_words(norm, patterns, max_words):
    """Find the first pattern that matches, then return up to max_words after it."""
    for pattern in patterns:
        m = re.search(pattern, norm)
        if m:
            rest = STOP_WORDS.split(m.group(1))[0].strip()
            words = rest.split()[:max_words]
            if words:
                return words
    return None


class ChatEngine:
    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT, device=None, reserve=120):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"{self.checkpoint_path.name} was not found. Run lesson6.py first."
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        self.config = GPTConfig(**checkpoint["config"])
        self.model = MiniGPT(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

        self.vocab = checkpoint["vocab"]
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for i, ch in enumerate(self.vocab)}
        self.newline_id = self.stoi["\n"]
        self.reserve = reserve
        self.max_prompt_chars = self.config.block_size - reserve
        self.history = []   # list of (clean_user_text, assistant_reply)
        self.facts = {}     # tiny "memory notebook": name, color, age, city

    def reset(self):
        """Forget the conversation so far (including the memory notebook)."""
        self.history = []
        self.facts = {}

    def _memory_step(self, text):
        """Handle simple memory facts reliably, like a real assistant's memory tool.

        The tiny neural net only knows the names it practiced and forgets
        anything that scrolls out of its 384-character window. So the chat
        program keeps a small notebook for name / favorite color / age / city /
        favorite animal / favorite food / hobby: when you tell it a fact it
        writes it down; when you ask about it, it reads the answer back.
        Everything else still goes to the model.
        Returns a reply string if this message was about a memory fact, else None.
        """
        norm = text.lower().replace("'", "").replace("\u2019", "")
        norm = re.sub(r"[^a-z0-9\s]", " ", norm)
        norm = re.sub(r"\s+", " ", norm).strip()
        if not norm:
            return None

        reply = None

        # ---- statements: remember the fact
        m = re.search(r"\bmy age is (\d{1,3})\b", norm) or re.search(
            r"\b(?:i am|im) (\d{1,3})(?: years? old| yo| years)?\b", norm
        )
        if m:
            self.facts["age"] = m.group(1)
            reply = f"Nice! {m.group(1)} is a great age. I will remember that."

        if reply is None:
            words = _take_words(
                norm, [r"\b(?:my name is|you can call me|call me)\s+(.+)$"], 2
            )
            if words is None:
                m = re.fullmatch(r"(?:i am|im) ([a-z][a-z\-]*)", norm)
                if m and m.group(1) not in NOT_A_NAME:
                    words = [m.group(1)]
            if words:
                name = " ".join(w.capitalize() for w in words)
                self.facts["name"] = name
                reply = f"Nice to meet you, {name}! I will remember your name."

        if reply is None:
            words = _take_words(
                norm,
                [r"\b(?:my favou?rite colou?r is|i like the colou?r)\s+(.+)$"],
                2,
            )
            if words:
                color = " ".join(words)
                self.facts["color"] = color
                reply = f"{color.title()} is a lovely color! I will remember that."

        if reply is None:
            words = _take_words(
                norm, [r"\bmy favou?rite animal is\s+(.+)$"], 2
            )
            if words:
                animal = " ".join(words)
                self.facts["animal"] = animal
                reply = f"{animal.title()} is a wonderful animal! I will remember that."

        if reply is None:
            words = _take_words(
                norm, [r"\bmy favou?rite (?:food|dish) is\s+(.+)$"], 3
            )
            if words:
                food = " ".join(words)
                self.facts["food"] = food
                reply = f"{food.title()} sounds delicious! I will remember that."

        if reply is None:
            words = _take_words(
                norm, [r"\bmy hobb(?:y|ies) (?:is|are)\s+(.+)$"], 3
            )
            if words:
                hobby = " ".join(words)
                self.facts["hobby"] = hobby
                reply = f"{hobby.title()} is a fun hobby! I will remember that."

        if reply is None:
            words = _take_words(
                norm,
                [r"\b(?:i live in|i am from|im from|i come from)\s+(.+)$"],
                3,
            )
            if words:
                city = " ".join(w.capitalize() for w in words)
                self.facts["city"] = city
                reply = f"{city} sounds like a nice place! I will remember that."

        if reply is not None:
            return reply

        # ---- questions: read the fact back
        field = None
        if re.search(r"\b(?:whats|what is|what was|tell me|remem\w*|know|did i say|did i tell you)\b.*\bmy name\b", norm) or norm == "who am i":
            field = "name"
        elif re.search(r"\b(?:how old am i|whats my age|what is my age|my age|remember how old|know how old)\b", norm):
            field = "age"
        elif re.search(r"\bmy favou?rite (colou?r|animal|food)\b", norm) and ASK_WORDS.search(norm):
            which = re.search(r"\bmy favou?rite (colou?r|animal|food)\b", norm).group(1)
            field = {"color": "color", "colour": "color", "animal": "animal", "food": "food"}[which]
        elif re.search(r"\b(?:colou?r do i like|hobby)\b", norm) and ASK_WORDS.search(norm):
            field = "color" if "colou" in norm else "hobby"
        elif re.search(
            r"\b(?:where do i live|where am i from|what city do i live in|remem\w* where i live|know where i live)\b",
            norm,
        ):
            field = "city"

        if field is None:
            return None
        value = self.facts.get(field)
        if not value:
            return BLANK_REPLIES[field]
        return {
            "name": f"Your name is {value}.",
            "color": f"Your favorite color is {value}.",
            "age": f"You are {value} years old.",
            "city": f"You live in {value}.",
            "animal": f"Your favorite animal is {value}.",
            "food": f"Your favorite food is {value}.",
            "hobby": f"Your hobby is {value}.",
        }[field]

    def clean_user(self, text):
        """Lowercase input and keep only characters the model knows."""
        return "".join(c for c in text.lower().strip() if c in self.stoi)

    def build_prompt(self, user):
        """Format recent history + the new user message, trimming oldest turns if needed."""
        blocks = [f"User: {u}\nAssistant: {a}" for u, a in self.history]
        blocks.append(f"User: {user}\nAssistant:")
        start = 0
        while start < len(blocks) - 1 and len("\n\n".join(blocks[start:])) > self.max_prompt_chars:
            start += 1
        return "\n\n".join(blocks[start:])

    @torch.no_grad()
    def _generate(self, prompt, temperature):
        ids = [self.stoi[c] for c in prompt]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(
            x,
            max_new_tokens=220,
            temperature=temperature,
            top_k=20 if temperature > 0 else None,
            stop_id=self.newline_id,
        )
        text = "".join(self.itos[int(i)] for i in out[0].tolist())
        return text[len(prompt):].strip()

    def reply(self, user, temperature=0.0, max_new=220):
        """Answer the user, remembering this exchange for the next turn.

        Follow-ups like "tell me another story" get a small repetition guard:
        if greedy decoding repeats a reply already in the history, we retry a
        few times with a little randomness (temperature 0.8-1.0) until we get
        a fresh answer. This is a tiny version of what real chat systems do
        with repetition penalties.
        """
        clean = self.clean_user(user)
        if not clean:
            return "(I did not understand any of those characters. Try plain English.)"

        calc_answer = arithmetic_reply(user)
        if calc_answer is not None:
            self.history.append((clean, calc_answer))
            return calc_answer

        memory_answer = self._memory_step(user)
        if memory_answer is not None:
            self.history.append((clean, memory_answer))
            return memory_answer

        prompt = self.build_prompt(clean)
        answer = self._generate(prompt, temperature)
        wants_another = any(k in clean for k in ("another", "one more", "again"))

        if wants_another:
            old_answers = {a.strip().lower() for _, a in self.history if a.strip()}
            attempt = 0
            while answer.strip().lower() in old_answers and attempt < 7:
                retry_temp = min(1.0, 0.8 + 0.05 * attempt)
                candidate = self._generate(prompt, retry_temp)
                if candidate:
                    answer = candidate
                attempt += 1

        if not answer:
            answer = "I am not sure what to say. Can you ask me in a different way?"

        self.history.append((clean, answer))
        return answer

    def run(self, lines, temperature=0.0):
        """Run a whole scripted conversation, returning [(user, reply), ...]."""
        self.reset()
        return [(line, self.reply(line, temperature=temperature)) for line in lines]
