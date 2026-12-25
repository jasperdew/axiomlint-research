"""Fresh sequence contracts and a closed Python tool with four possible bindings."""

import hashlib
import json
import operator
import random
from pathlib import Path

P = Path(__file__).parent
AUTHORS = ("llama", "q15")
# Statistics are supplied by the interface. Only the comparison is model-bound.
STATS = (
    ("the sum of the entries", (-10, -2, 3, 11), sum),
    ("the smallest entry", (-9, -7, -5, -3), min),
    ("the largest entry", (3, 5, 7, 9), max),
    ("the number of distinct entries", (3, 4, 5, 6), lambda v: len(set(v))),
    (
        "the largest entry minus the smallest",
        (8, 12, 15, 17),
        lambda v: max(v) - min(v),
    ),
    ("the sum of the absolute values", (13, 20, 27, 34), lambda v: sum(map(abs, v))),
    (
        "the number of strictly negative entries",
        (1, 2, 3, 4),
        lambda v: sum(t < 0 for t in v),
    ),
    (
        "the largest absolute difference between adjacent entries",
        (5, 8, 11, 14),
        lambda v: max(abs(a - b) for a, b in zip(v, v[1:])),
    ),
)
WORDS = ("is below", "is at most", "exceeds", "is at least")
SYMBOLS = ("<", "<=", ">", ">=")
OPS = (operator.lt, operator.le, operator.gt, operator.ge)


def run_tool(stat, op, x, t):
    if stat not in range(8) or op not in range(4):
        raise ValueError("unrecognized operation")
    return OPS[op](STATS[stat][2](x), t)


def reference(stat, op, x, t):
    lo = hi = prev = x[0]
    total = absolute = negative = jump = 0
    distinct = []
    for v in x:
        total += v
        if v < lo:
            lo = v
        if v > hi:
            hi = v
        if v not in distinct:
            distinct.append(v)
        absolute += v if v >= 0 else -v
        negative += int(v < 0)
        if v - prev > jump:
            jump = v - prev
        if prev - v > jump:
            jump = prev - v
        prev = v
    value = [total, lo, hi, len(distinct), hi - lo, absolute, negative, jump][stat]
    return (value <= t - 1, value < t + 1, value >= t + 1, value > t - 1)[op]


def generate():
    rng = random.Random(560231)
    seen = set()
    for s, (desc, thresholds, _) in enumerate(STATS):
        for op, word in enumerate(WORDS):
            positions = rng.sample(range(4), 4)
            for k, t in enumerate(thresholds):
                options = [a for a in range(4) if a != op]
                rng.shuffle(options)
                options.insert(positions[k], op)
                task = f"s{s}-o{op}-k{k}"
                spec = f"Given a list of integers, return True exactly when {desc} {word} {t}. Otherwise return False."
                for i in range(4):
                    while True:
                        x = tuple(rng.randint(-9, 9) for _ in range(rng.randint(3, 8)))
                        if x not in seen:
                            break
                    seen.add(x)
                    call = f"f({list(x)})"
                    uid = hashlib.sha256((spec + "|" + call).encode()).hexdigest()
                    yield dict(
                        uid=uid,
                        task=task,
                        stat=s,
                        op=op,
                        t=t,
                        item=i,
                        x=list(x),
                        options=options,
                        spec=spec,
                        call=call,
                    )


def save_inputs():
    rows = list(generate())
    (P / "tasks.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    save_inputs()
