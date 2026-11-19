"""Check a final answer against a task. Used locally and copied into the Colab notebooks. No model."""
import ast
import re
from fractions import Fraction


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return Fraction(node.value), [node.value]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, na = _eval(node.left)
        b, nb = _eval(node.right)
        if isinstance(node.op, ast.Add):
            v = a + b
        elif isinstance(node.op, ast.Sub):
            v = a - b
        elif isinstance(node.op, ast.Mult):
            v = a * b
        else:
            if b == 0:
                raise ValueError("division by zero")
            v = a / b
        return v, na + nb
    raise ValueError("not allowed: " + type(node).__name__)


LATEX = [("\\times", "*"), ("\\cdot", "*"), ("\\ast", "*"), ("\\div", "/"), ("\\left", ""), ("\\right", ""),
         ("\\(", ""), ("\\)", ""), ("\\[", ""), ("\\]", "")]
ARROWS = r"=|→|⇒|->"


def clean(line):
    """Drop markdown and LaTeX wrappers (\\boxed{...}, $...$, **...**), list markers, an "Answer:" label, periods."""
    line = line.replace("**", "").replace("$", "").replace("`", "")
    line = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", line)
    for a, b in LATEX:
        line = line.replace(a, b)
    line = re.sub(r"\\[A-Za-z]+", "", line).replace("{", "").replace("}", "")
    line = re.sub(r"^\s*(?:[#>*•\-–]+|\d+[.)])\s+", "", line)
    line = re.sub(r"^\s*(?:final\s+)?answer\b\s*(?:is\b)?\s*[:：]?\s*", "", line, flags=re.I)
    line = re.sub(r"\.(?!\d)", "", line)
    return line.strip()


def lines(answer, n=4):
    """The first n lines with content, skipping code fences."""
    out = []
    for l in answer.splitlines():
        if l.strip().startswith("```"):
            continue
        c = clean(l)
        if c:
            out.append(c)
        if len(out) == n:
            break
    return out


def _from_pool(used, numbers):
    pool = list(numbers)
    for u in used:
        if u not in pool:
            return False
        pool.remove(u)
    return True


def _countdown(task, line):
    for a, b in (("×", "*"), ("·", "*"), ("⋅", "*"), ("∗", "*"), ("÷", "/"), ("−", "-"), ("–", "-")):
        line = line.replace(a, b)
    line = re.sub(r"(?<=[\d)\s])[xX](?=[\s\d(])", "*", line)
    for part in re.split(ARROWS, line):                     # "expr = 798" or "798 = expr"
        expr = re.sub(r"[^0-9+\-*/(). ]", "", part).strip()  # a leading space is a syntax error in eval
        if not expr:
            continue
        try:
            value, used = _eval(ast.parse(expr, mode="eval"))
        except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
            continue
        if value == task["target"] and _from_pool(used, task["numbers"]):
            return True
    return False


def _subset(task, text):
    for part in re.split(ARROWS, text):
        used = [int(x) for x in re.findall(r"\d+", part) if int(x) != task["target"]]   # the target is never in the pool
        if used and sum(used) == task["target"] and _from_pool(used, task["numbers"]):
            return True
    return False


def check(task, answer):
    """True if one of the first lines of the answer solves the task (always False for an impossible task)."""
    f = task["family"]
    cand = lines(answer)
    if f == "countdown":
        return any(_countdown(task, l) for l in cand)
    if f == "anagram":
        return any(w.lower() in task["valid"] for l in cand for w in re.findall(r"[A-Za-z]+", l))
    if f == "subset":
        return any(_subset(task, l) for l in cand + [" , ".join(lines(answer, 8))])   # also a list over several lines
    raise KeyError(f)
