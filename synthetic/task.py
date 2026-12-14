"""Controlled synthetic reasoning task: Modular Variable Graph (MVG).

A problem is a shuffled list of assignments over Z_P, e.g.

    a=5 ; f=c*a ; c=a+7 ; d=f-3 ; b=2 ; e=b*c ; ? d

The query variable sits at the end of a dependency chain of length `depth`
(the "needed" steps); `distractor` variables are computable but irrelevant.
Every intermediate value is known exactly, so step-level (process)
correctness can be verified without any learned verifier.

Supervision formats (what the student is trained to emit after `|`):
    O      answer only                                  ANS 4
    F      verbose teacher: all variables in a random topological order
           plus redundant CHK (verification) lines      c=5+7=12 ; CHK c=12 ; f=12*5=14 ; ...
    K      key steps only (the dependency chain)        c=5+7=12 ; f=12*5=14 ; d=14-3=11 ; ANS 11
    Kv     key steps, values only (terse)               c=12 ; f=14 ; d=11 ; ANS 11
    S2     key steps merged in pairs (compressed)       f=(5+7)*5=14 ; d=14-3=11 ; ANS 11
    E      key steps with injected errors + correction  c=5+7=15 WAIT c=5+7=12 ; ...
    C      key-step structure, all numbers corrupted, correct final answer

Process-corruption types for the filtering experiment (applied to K or F traces):
    rand_local    one step result replaced by a random wrong value, not propagated
    sys_local     every '*' result shifted by +1 (systematic misconception), not propagated
    sys_unfaith   '*' shifted by +1 and propagated, final answer still correct (unfaithful)
    sys_wrong     '*' shifted by +1 and propagated, final answer follows the trace (wrong)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

P = 23
OPS = ["+", "-", "*"]
VARS = list("abcdefghijklmnopqrstuvwxyz")
SPECIAL = ["<pad>", "<bos>", "<eos>", "|", "ANS", "WAIT", "CHK", "(", ")", "=", ";", "?"]
NUMS = [str(i) for i in range(P)]
VOCAB = SPECIAL + OPS + VARS + NUMS
STOI = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, EOS, SEP = STOI["<pad>"], STOI["<bos>"], STOI["<eos>"], STOI["|"]

FORMATS = ["O", "F", "K", "Kv", "S2", "E", "C"]
CORRUPTIONS = ["none", "rand_local", "sys_local", "sys_unfaith", "sys_wrong"]


def apply_op(x: int, op: str, y: int) -> int:
    if op == "+":
        return (x + y) % P
    if op == "-":
        return (x - y) % P
    return (x * y) % P


def sys_op(x: int, op: str, y: int) -> int:
    """The systematically-wrong teacher: multiplication is off by one."""
    r = apply_op(x, op, y)
    return (r + 1) % P if op == "*" else r


@dataclass
class Problem:
    leaves: dict
    defs: dict  # var -> (a, op, b); operand = ("v", name) | ("c", const)
    needed: list
    distractors: list
    values: dict
    order: list = field(default_factory=list)

    @property
    def query(self) -> str:
        return self.needed[-1]

    @property
    def answer(self) -> int:
        return self.values[self.query]

    @property
    def depth(self) -> int:
        return len(self.needed)


def _operand_val(o, values):
    return values[o[1]] if o[0] == "v" else o[1]


def gen_problem(rng: random.Random, depth: int, n_distract: int, n_leaves: int) -> Problem:
    names = rng.sample(VARS, n_leaves + depth + n_distract)
    leaves = names[:n_leaves]
    needed = names[n_leaves:n_leaves + depth]
    distract = names[n_leaves + depth:]
    values = {v: rng.randrange(P) for v in leaves}
    defs = {}

    def side_operand():
        if rng.random() < 0.6:
            return ("v", rng.choice(leaves))
        return ("c", rng.randrange(1, P))

    for i, v in enumerate(needed):
        a = ("v", rng.choice(leaves)) if i == 0 else ("v", needed[i - 1])
        b = side_operand()
        if rng.random() < 0.5:
            a, b = b, a
        op = rng.choice(OPS)
        defs[v] = (a, op, b)
        values[v] = apply_op(_operand_val(a, values), op, _operand_val(b, values))

    pool = leaves + needed
    for d in distract:
        a = ("v", rng.choice(pool))
        b = side_operand()
        if rng.random() < 0.5:
            a, b = b, a
        op = rng.choice(OPS)
        defs[d] = (a, op, b)
        values[d] = apply_op(_operand_val(a, values), op, _operand_val(b, values))
        pool.append(d)

    order = leaves + needed + distract
    rng.shuffle(order)
    return Problem(leaves={v: values[v] for v in leaves}, defs=defs, needed=needed,
                   distractors=distract, values=values, order=order)


def sample_problem(rng: random.Random, depth_range=(2, 8), distract_range=(1, 4), leaves_range=(2, 3)) -> Problem:
    return gen_problem(rng, rng.randint(*depth_range), rng.randint(*distract_range), rng.randint(*leaves_range))


# ---------------------------------------------------------------- rendering

def _operand_tok(o):
    return o[1] if o[0] == "v" else str(o[1])


def problem_tokens(pb: Problem) -> list:
    toks = []
    for v in pb.order:
        if v in pb.leaves:
            toks += [v, "=", str(pb.leaves[v]), ";"]
        else:
            a, op, b = pb.defs[v]
            toks += [v, "=", _operand_tok(a), op, _operand_tok(b), ";"]
    return toks + ["?", pb.query]


def _topo_order(pb: Problem, rng: random.Random) -> list:
    remaining = set(pb.needed) | set(pb.distractors)
    known = set(pb.leaves)
    out = []
    while remaining:
        ready = [v for v in remaining
                 if all(o[0] == "c" or o[1] in known for o in (pb.defs[v][0], pb.defs[v][2]))]
        v = rng.choice(sorted(ready))
        out.append(v)
        known.add(v)
        remaining.remove(v)
    return out


def _step(v, xa, op, xb, r):
    return [v, "=", str(xa), op, str(xb), "=", str(r), ";"]


def _chain(pb: Problem, op_fn=apply_op):
    """Evaluate the needed chain with a (possibly wrong) operator.
    Returns per-step (var, shown_a, op, shown_b, result) using propagated values."""
    vals = dict(pb.leaves)
    steps = []
    for v in pb.needed:
        a, op, b = pb.defs[v]
        xa, xb = _operand_val(a, vals), _operand_val(b, vals)
        r = op_fn(xa, op, xb)
        vals[v] = r
        steps.append((v, xa, op, xb, r))
    return steps


def solution(pb: Problem, fmt: str, rng: random.Random, corruption: str = "none",
             err_rate: float = 0.3, chk_rate: float = 0.25):
    """Returns (tokens, tags) where tags mark token roles:
    'n' normal, 'x' injected wrong value (for loss masking), 'd' redundant (distractor/CHK)."""
    toks, tags = [], []

    def emit(ts, tag="n"):
        toks.extend(ts)
        tags.extend([tag] * len(ts))

    ans = pb.answer
    if fmt == "O":
        emit(["ANS", str(ans)])
        return toks, tags

    if fmt == "F":
        needed = set(pb.needed)
        order = _topo_order(pb, rng)
        op_fn = sys_op if corruption in ("sys_unfaith", "sys_wrong") else apply_op
        vals = dict(pb.leaves)
        for v in order:
            a, op, b = pb.defs[v]
            vals[v] = op_fn(_operand_val(a, vals), op, _operand_val(b, vals))
        local_v = rng.choice(order) if corruption == "rand_local" else None
        for v in order:
            a, op, b = pb.defs[v]
            xa, xb, r = _operand_val(a, vals), _operand_val(b, vals), vals[v]
            if v == local_v:
                r = (r + rng.randrange(1, P)) % P
            elif corruption == "sys_local" and op == "*":
                r = (r + 1) % P
            tag = "n" if v in needed else "d"
            emit(_step(v, xa, op, xb, r), tag)
            if rng.random() < chk_rate:
                emit(["CHK", v, "=", str(r), ";"], "d")
        emit(["ANS", str(vals[pb.query] if corruption == "sys_wrong" else ans)])
        return toks, tags

    if fmt in ("K", "E", "C"):
        if corruption in ("sys_unfaith", "sys_wrong"):
            steps = _chain(pb, sys_op)
        else:
            steps = _chain(pb)
        local_idx = rng.randrange(len(steps)) if corruption == "rand_local" else -1
        final = steps[-1][4] if corruption == "sys_wrong" else ans
        for i, (v, xa, op, xb, r) in enumerate(steps):
            if corruption == "rand_local" and i == local_idx:
                r = (r + rng.randrange(1, P)) % P
            elif corruption == "sys_local" and op == "*":
                r = (r + 1) % P
            if fmt == "C":
                xa, xb, r = rng.randrange(P), rng.randrange(P), rng.randrange(P)
            if fmt == "E" and rng.random() < err_rate:
                wrong = (r + rng.randrange(1, P)) % P
                emit([v, "=", str(xa), op, str(xb), "="])
                emit([str(wrong)], "x")
                emit(["WAIT"])
            emit(_step(v, xa, op, xb, r))
        emit(["ANS", str(final)])
        return toks, tags

    if fmt == "Kv":
        for v in pb.needed:
            emit([v, "=", str(pb.values[v]), ";"])
        emit(["ANS", str(ans)])
        return toks, tags

    if fmt == "S2":
        steps = _chain(pb)
        i = 0
        while i < len(steps):
            if i + 1 < len(steps):
                v1, xa1, op1, xb1, r1 = steps[i]
                v2 = steps[i + 1][0]
                a2, op2, b2 = pb.defs[v2]
                inner = ["(", str(xa1), op1, str(xb1), ")"]
                if a2 == ("v", v1):
                    expr = inner + [op2, str(_operand_val(b2, pb.values))]
                else:
                    expr = [str(_operand_val(a2, pb.values)), op2] + inner
                emit([v2, "="] + expr + ["=", str(pb.values[v2]), ";"])
                i += 2
            else:
                v, xa, op, xb, r = steps[i]
                emit(_step(v, xa, op, xb, r))
                i += 1
        emit(["ANS", str(ans)])
        return toks, tags

    raise ValueError(fmt)


def encode(toks):
    return [STOI[t] for t in toks]


def decode(ids):
    return [VOCAB[i] for i in ids]


# ---------------------------------------------------------------- parsing / verification

def parse_solution(toks: list):
    """Parse generated tokens (after `|`) into steps + answer.
    Returns dict(steps=[(var, result, retracted, kind)], answer=int|None)."""
    steps, answer = [], None
    seg = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == "<eos>":
            break
        if t == "ANS":
            if i + 1 < len(toks) and toks[i + 1].isdigit():
                answer = int(toks[i + 1])
            break
        if t in (";", "WAIT"):
            if seg:
                kind = "chk" if seg[0] == "CHK" else "step"
                body = seg[1:] if kind == "chk" else seg
                if len(body) >= 3 and body[0] in VARS and body[-1].isdigit():
                    steps.append((body[0], int(body[-1]), t == "WAIT", kind))
                else:
                    steps.append((None, None, t == "WAIT", "malformed"))
            seg = []
        else:
            seg.append(t)
        i += 1
    return {"steps": steps, "answer": answer}


def score_solution(pb: Problem, toks: list) -> dict:
    parsed = parse_solution(toks)
    steps = [s for s in parsed["steps"] if not s[2]]
    n_wait = sum(1 for s in parsed["steps"] if s[2])
    ans = parsed["answer"]
    correct = ans == pb.answer
    res = {"correct": bool(correct), "has_answer": ans is not None, "n_wait": n_wait,
           "n_gen": len(toks)}
    if steps:
        ok = [s[0] is not None and s[0] in pb.values and pb.values[s[0]] == s[1] for s in steps]
        res["process_valid"] = bool(all(ok))
        res["step_acc"] = sum(ok) / len(ok)
        q_vals = [s[1] for s in steps if s[0] == pb.query]
        res["faithful"] = bool(q_vals[-1] == ans) if (q_vals and ans is not None) else None
        mul = [s for s in steps if s[0] in pb.defs and pb.defs[s[0]][1] == "*"]
        if mul:
            res["sys_adopt"] = sum(1 for s in mul if s[1] == (pb.values[s[0]] + 1) % P) / len(mul)
    return res


if __name__ == "__main__":
    rng = random.Random(0)
    pb = gen_problem(rng, 4, 2, 2)
    print(" ".join(problem_tokens(pb)), "| answer", pb.answer)
    for f in FORMATS:
        t, g = solution(pb, f, random.Random(1))
        print(f"{f:3s}", " ".join(t), score_solution(pb, t + ["<eos>"]))
    for fmt in ("K", "F"):
        for c in CORRUPTIONS[1:]:
            t, _ = solution(pb, fmt, random.Random(1), corruption=c)
            print(f"{fmt} {c:12s}", " ".join(t), score_solution(pb, t))
