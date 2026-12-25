"""A4b fixed-size panel. Only base prompts, no model-generated code execution."""

import sys
import time

from followup.collect import HERE, write
from followup.predicates import panel
from followup.score import Engine, boundary, prompt


def run(key, engine=None):
    start = time.monotonic()
    rows = list(panel())
    e = Engine(key) if engine is None else engine
    texts = [prompt(key, r["spec"], r["call"], "base") for r in rows]
    print("context tokens", boundary(e.encode, texts[0])[1], flush=True)
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    for off in range(0, len(rows), 8):
        idx = order[off : off + 8]
        batch = [texts[i] for i in idx]
        s, n, _, dtype = e.batch(batch)
        if off == 0:
            again = e.batch(batch)[0]
            print(
                key,
                "repeat",
                max(abs(x - y) for x, y in zip(s, again)),
                dtype,
                flush=True,
            )
        for i, v, count in zip(idx, s, n):
            rows[i].update(base=v, tokens=count)
        if off % 96 == 0:
            print(key, off, round(time.monotonic() - start, 1), flush=True)
    write(HERE / f"fixed_{key}.csv", rows)
    print(
        key,
        "done",
        len(rows),
        sum(r["tokens"] for r in rows),
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
