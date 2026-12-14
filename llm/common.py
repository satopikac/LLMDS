"""Shared utilities for the LLM tier: data, answer extraction, step verification, error injection."""
from __future__ import annotations

import json
import os
import random
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "cache", "data")
TEACHER_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
STUDENT_PROMPT = "Question: {q}\nAnswer: "


# ------------------------------------------------------------------ io

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_split(name):
    """Returns list of dict(id, question, gold, kind) where kind in {num, math}."""
    rows = []
    if name.startswith("gsm8k"):
        split = name.split("_")[1]
        for i, r in enumerate(read_jsonl(os.path.join(DATA_DIR, f"gsm8k_{split}.jsonl"))):
            gold = r["answer"].split("####")[-1].strip().replace(",", "")
            rows.append({"id": f"{name}-{i}", "question": r["question"], "gold": gold, "kind": "num"})
    elif name == "svamp":
        for split in ("train", "test"):
            for r in read_jsonl(os.path.join(DATA_DIR, f"SVAMP_{split}.jsonl")):
                q = r["Body"].strip()
                q = (q if q.endswith(".") else q + ".") + " " + r["Question"].strip()
                rows.append({"id": f"svamp-{r['ID']}", "question": q, "gold": str(r["Answer"]), "kind": "num"})
    elif name == "math500":
        for i, r in enumerate(read_jsonl(os.path.join(DATA_DIR, "MATH-500_test.jsonl"))):
            rows.append({"id": f"math500-{i}", "question": r["problem"], "gold": r["answer"], "kind": "math",
                         "level": r.get("level")})
    else:
        raise ValueError(name)
    return rows


# ------------------------------------------------------------------ answers

def last_boxed(text: str):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def to_number(s):
    if s is None:
        return None
    s = s.strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace("\\!", "")
    s = s.replace("dfrac", "frac")
    m = re.fullmatch(r"\s*\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}\s*", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except (ValueError, ZeroDivisionError):
            return None
    nums = _NUM_RE.findall(s)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def extract_answer(text: str):
    b = last_boxed(text)
    if b is not None:
        return b
    m = re.findall(r"answer is[:\s]*\$?([^\n]*)", text)
    if m:
        return m[-1]
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def is_correct(pred, gold, kind="num"):
    if pred is None:
        return False
    if kind == "math":
        try:
            from math_verify import parse, verify
            return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$")))
        except Exception:
            return pred.strip().replace(" ", "") == gold.strip().replace(" ", "")
    p, g = to_number(pred), to_number(gold)
    if p is None or g is None:
        return False
    return abs(p - g) <= 1e-4 * max(1.0, abs(g))


# ------------------------------------------------------------------ step verification

_N = r"\d+(?:,\d{3})*(?:\.\d+)?"
_OPS = {"+": "+", "-": "-", "*": "*", "/": "/", "×": "*", "÷": "/", "\\times": "*", "\\cdot": "*", "\\div": "/"}
# binary equations in raw text: a op b = c (used both for checking and for controlled injection)
BIN_EQ = re.compile(
    rf"(?<![\d.,])(?P<a>{_N})\s*(?P<op>\\times|\\cdot|\\div|[+\-*/×÷])\s*(?P<b>{_N})\s*=\s*\$?\\?\$?\s*(?P<c>{_N})(?![\d]|\s*%|\s*\\%)")
# chains of numeric expressions e1 = e2 = ... after LaTeX normalisation, for checking only
_EXPR = rf"[( \t]*-?[ \t]*{_N}(?:[ \t)]*[-+*/][ \t(]*{_N})*[ \t)]*"
_CHAIN = re.compile(rf"(?<![\w.]){_EXPR}(?:\s*=\s*{_EXPR})+")
_HAS_OP = re.compile(r"\d[ \t)]*[-+*/][ \t(]*\d")


def _num(s):
    return float(s.replace(",", ""))


def _close(actual, claimed):
    if abs(actual - claimed) <= 1e-6 * max(1.0, abs(actual)):
        return True
    for nd in (0, 1, 2):
        if abs(round(actual, nd) - claimed) < 1e-9:
            return True
    return False


def normalise_math(text):
    t = text.replace("\\times", "*").replace("×", "*").replace("\\cdot", "*").replace("\\div", "/").replace("÷", "/")
    t = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
    t = t.replace("\\left", "").replace("\\right", "").replace("\\$", "").replace("$", "")
    t = t.replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ")
    t = t.replace("**", "").replace("{,}", ",")
    t = re.sub(r"(\d)\s*\\?%\s*(?:\\text\{\s*of\s*\}|of)\s*", r"\1/100 * ", t)
    t = re.sub(r"\)\s*(?:\\text\{\s*of\s*\}|of)\s*(?=[\d(])", ") * ", t)
    t = t.replace(")(", ")*(")
    return t


def _balance(e):
    e = e.strip()
    while e.startswith("(") and e.count("(") > e.count(")"):
        e = e[1:].strip()
    while e.endswith(")") and e.count(")") > e.count("("):
        e = e[:-1].strip()
    return e


def _eval(e):
    try:
        return float(eval(e.replace(",", ""), {"__builtins__": {}}, {}))
    except Exception:
        return None


def check_equations(text):
    """Re-compute every explicit arithmetic equation chain e1 = e2 = ...; each adjacent pair with an operator
    yields (expr, claimed, actual, ok). Chains that continue a symbolic expression (2x + 12 + 1 = 16) are skipped."""
    t = normalise_math(text)
    out = []
    for m in _CHAIN.finditer(t):
        before = t[:m.start()].rstrip()
        prev = before[-1:] if before else ""
        if prev and (prev in "+-*/^)" or prev.isdigit()):
            continue
        if prev == "(" and before[-2:-1].isalnum():
            continue
        chain = m.group(0)
        after = t[m.start() + len(chain.rstrip()):]
        if chain.lstrip(" \t(").startswith("-"):
            if prev.isalnum() or prev == "}":
                continue
            if prev not in ("=", "(") and re.match(r"[ \t(]*-\s", chain):
                chain = chain.replace("-", "", 1)
        parts = [_balance(p) for p in re.split(r"\s*=\s*", chain.strip())]
        if (prev.isalpha() or prev == "}") and not _HAS_OP.search(parts[0]):
            parts = parts[1:]
        if re.match(r"[\w^]|\.\d|\s*[%^]|\s*\\%|[ \t]*[-+*/][ \t]*[\w\\(]|[ \t]*\(|[ \t]*[A-Za-z](?:_|\b)", after):
            parts = parts[:-1]
        vals = [_eval(p) for p in parts]
        for i in range(len(parts) - 1):
            lhs, rhs = parts[i], parts[i + 1]
            if vals[i] is None or vals[i + 1] is None or not (_HAS_OP.search(lhs) or _HAS_OP.search(rhs)):
                continue
            out.append((lhs, vals[i + 1], vals[i], _close(vals[i], vals[i + 1])))
    return out


def process_stats(text):
    eqs = check_equations(text)
    mul = [e for e in eqs if "*" in e[0]]
    return {"n_eq": len(eqs), "process_valid": all(e[3] for e in eqs), "n_bad_eq": sum(not e[3] for e in eqs),
            "n_mul": len(mul), "n_mul_plus1": sum(_close(e[2] + 1, e[1]) for e in mul)}


# ------------------------------------------------------------------ controlled error injection

def find_binary_eqs(text):
    """Correct binary equations a op b = c, with the character span of c."""
    res = []
    for m in BIN_EQ.finditer(text):
        a, b, c = _num(m.group("a")), _num(m.group("b")), _num(m.group("c"))
        op = _OPS[m.group("op")]
        try:
            actual = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else None}[op]
        except Exception:
            actual = None
        if actual is None or not _close(actual, c):
            continue
        res.append({"span": (m.start("c"), m.end("c")), "a": m.group("a"), "b": m.group("b"),
                    "op_raw": m.group("op"), "op": op, "c": m.group("c"), "value": c})
    return res


def _fmt_like(value, template):
    if "." in template:
        nd = len(template.split(".")[1])
        return f"{value:.{nd}f}"
    v = int(round(value))
    return f"{v:,}" if "," in template else str(v)


def wrong_value(eq, rng, mode):
    v = eq["value"]
    if mode == "sys":
        w = v + 1
    else:
        mag = max(2, int(abs(v) * 0.3))
        d = 0
        while d == 0 or v + d < 0:
            d = rng.randint(-mag, mag)
        w = v + d
    return _fmt_like(w, eq["c"])


def corrupt_trace(text, rng, mode):
    """mode='rand': one random binary equation gets a random wrong result (not propagated).
    mode='sys': every multiplication result is off by +1 (systematic, not propagated).
    Returns (new_text, n_corrupted)."""
    eqs = find_binary_eqs(text)
    if mode == "sys":
        targets = [e for e in eqs if e["op"] == "*"]
    else:
        targets = [rng.choice(eqs)] if eqs else []
    for e in sorted(targets, key=lambda e: -e["span"][0]):
        s, t = e["span"]
        text = text[:s] + wrong_value(e, rng, mode) + text[t:]
    return text, len(targets)


def inject_correction(text, rng):
    """Insert one 'error -> Wait -> correction' episode at a random binary equation.
    Returns (new_text, (start, end) span of the wrong value) or (text, None)."""
    eqs = find_binary_eqs(text)
    if not eqs:
        return text, None
    e = rng.choice(eqs)
    s, t = e["span"]
    wrong = wrong_value(e, rng, "rand")
    fix = f"{wrong}. Wait, that's not right: {e['a']} {e['op_raw']} {e['b']} = {e['c']}"
    return text[:s] + fix + text[t:], (s, s + len(wrong))


# ------------------------------------------------------------------ step segmentation

def split_think(text):
    """Split a thinking-mode output into (thinking paragraphs, final summary)."""
    if "</think>" in text:
        think, summary = text.split("</think>", 1)
        think = think.replace("<think>", "").strip()
    else:
        think, summary = "", text
    paras = [p.strip() for p in think.split("\n\n") if p.strip()]
    return paras, summary.strip()


def join_think(paras, summary):
    return "<think>\n" + "\n\n".join(paras) + "\n</think>\n\n" + summary
