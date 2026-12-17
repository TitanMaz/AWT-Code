# calculator.py -- A tiny, safe calculator used by MiniChat and SmartChat.
#
# A small language model can memorize 1-digit math facts, but it cannot really
# add 12 + 9 or 17 * (3 + 5). Real assistants solve this with a TOOL: the chat
# program spots arithmetic in your message, evaluates it exactly in Python,
# and uses that answer instead of letting the model guess.
#
# Only basic arithmetic is allowed (+, -, *, /, //, %, ** and parentheses).
# Nothing here can run arbitrary code.

import ast
import operator
import re

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100:
                raise ValueError("exponent too large")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError
        result = _BINOPS[type(node.op)](left, right)
        if abs(result) > 1e18:
            raise ValueError("number too large")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_node(node.operand))
    raise ValueError("not simple arithmetic")


def evaluate_expression(expression):
    """Safely evaluate an arithmetic expression string. Returns int or float."""
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree)


def _format_number(value):
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(round(value, 6)).rstrip("0").rstrip(".")


def _normalize(text):
    t = text.lower().strip()
    t = t.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    # "subtract B from A" -> "A - B" (must come before generic word swaps)
    t = re.sub(
        r"\bsubtract\s+(-?\d+(?:\.\d+)?)\s+from\s+(-?\d+(?:\.\d+)?)\b",
        r"\2 - \1",
        t,
    )
    t = re.sub(
        r"\badd\s+(-?\d+(?:\.\d+)?)\s+(?:and|to)\s+(-?\d+(?:\.\d+)?)\b",
        r"\1 + \2",
        t,
    )
    t = re.sub(
        r"\bmultiply\s+(-?\d+(?:\.\d+)?)\s+(?:and|by)\s+(-?\d+(?:\.\d+)?)\b",
        r"\1 * \2",
        t,
    )
    t = re.sub(
        r"\bdivide\s+(-?\d+(?:\.\d+)?)\s+by\s+(-?\d+(?:\.\d+)?)\b",
        r"\1 / \2",
        t,
    )
    word_ops = [
        (r"\bmultiplied by\b", " * "),
        (r"\bdivided by\b", " / "),
        (r"\bto the power of\b", " ** "),
        (r"\bsquared\b", " ** 2"),
        (r"\bplus\b", " + "),
        (r"\bminus\b", " - "),
        (r"\btimes\b", " * "),
        (r"\bover\b", " / "),
        (r"(?<=\d)\s*x\s*(?=\d)", " * "),
    ]
    for pattern, repl in word_ops:
        t = re.sub(pattern, repl, t)

    # Remove common question wording around the expression.
    prefixes = [
        "what is the value of", "what is the answer to", "what is the result of",
        "what is", "what are", "whats", "what's", "how much is", "how much does",
        "calculate", "compute", "solve", "evaluate", "work out", "tell me",
        "can you", "please", "the answer to",
    ]
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if t.startswith(prefix + " "):
                t = t[len(prefix):].strip()
                changed = True
    t = re.sub(r"=\s*\??\s*$", "", t)
    return t.strip()


def arithmetic_reply(text):
    """If the user message asks for arithmetic, return the answer string.

    Otherwise return None so the normal chat model can reply.
    Example: 'what is 12 + 9?' -> '12 + 9 = 21.'
    """
    guess = _normalize(text)
    if not re.search(r"\d", guess):
        return None

    # Pull out a clean arithmetic fragment (digits, operators, parentheses, spaces).
    candidates = re.findall(r"[0-9+\-*/().%\s]+", guess)
    for candidate in sorted(candidates, key=len, reverse=True):
        expr = candidate.strip().rstrip(".")
        if not expr or len(expr) > 80 or not re.search(r"\d", expr):
            continue
        # Needs an operator between numbers, e.g. "12+9", "5 * (2+1)".
        if not re.search(r"\d\s*[+\-*/%]\s*[\d(]|\d\s*\*\*|\d\s*\(", expr):
            continue
        # Must not start or end with a binary operator (except "**" weirdness).
        if re.search(r"[+\-*/%]\s*$", expr) and not expr.endswith("**"):
            continue
        try:
            value = evaluate_expression(expr)
        except ZeroDivisionError:
            return "I cannot divide by zero."
        except Exception:
            continue
        display = re.sub(r"\s+", " ", expr).strip()
        display = re.sub(r"\s*\*\*\s*", " ^ ", display)
        display = re.sub(r"\s*([+\-*/%])\s*", r" \1 ", display).strip()
        display = re.sub(r"\s+", " ", display)
        return f"{display} = {_format_number(value)}."
    return None


if __name__ == "__main__":
    tests = [
        "what is 12 + 9?",
        "what's 12 + 9",
        "what is 8 * 7?",
        "what is 2 plus 3 times 4?",
        "whats 17 x 3",
        "calculate (12 + 9) * 2",
        "add 12 and 9",
        "subtract 7 from 20",
        "multiply 6 and 7.",
        "divide 100 by 4",
        "what is 10 / 4?",
        "what is 10 / 0?",
        "what is 2 ** 10?",
        "what is the capital of france?",
        "my favorite color is green",
        "i am 12 years old",
        "tell me a joke",
    ]
    for q in tests:
        print(f"{q!r:45} -> {arithmetic_reply(q)!r}")
