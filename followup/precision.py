"""Exploratory second pass on fixed inputs. Preserve first-run primary results."""

import sys
import time

from followup.predicates import panel
from followup.torch_cpu import CPU, HERE, prompt, write

if __name__ == "__main__":
    start = time.monotonic()
    key = sys.argv[1]
    engine = CPU(key)
    engine.check_head = True
    rows = list(panel())
    texts = [prompt(key, r["spec"], r["call"], "base") for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    for off in range(0, len(rows), 8):
        idx = order[off : off + 8]
        s, n, _, _ = engine.batch([texts[i] for i in idx])
        for i, v, a, t in zip(idx, s, engine.direct, n):
            rows[i].update(repeat=v, head32=a, tokens=t)
        if off % 96 == 0:
            print(key, off, round(time.monotonic() - start, 1), flush=True)
    write(HERE / f"precision_{key}.csv", rows)
    print("elapsed", time.monotonic() - start)
