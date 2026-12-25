"""Experimental release checks over public metadata. No package code."""

import json
import random
from pathlib import Path

from packaging.version import Version

from delegation.tasks import OPS, SYMBOLS

P = Path(__file__).parent
WORDS = ("is older than", "is at most", "is newer than", "is at least")


def triple(s):
    x = tuple(map(int, s.split(".")))
    assert len(x) == 3
    return x


def reference(v, a, op):
    x, y = map(triple, (v, a))
    return (x < y, x <= y, x > y, x >= y)[op]


def execute(v, a, op):
    return OPS[op](Version(v), Version(a))


def generate():
    data = json.loads((P / "versions.json").read_text())
    assert list(data) == (P / "projects.txt").read_text().split()
    rng = random.Random(817103)
    for project, record in data.items():
        vs = record["versions"]
        if len(vs) < 8:
            continue
        assert vs == sorted(set(vs), key=triple)
        slots = rng.sample(range(4), 4)
        for j, index in enumerate(rng.sample(range(1, len(vs) - 1), 4)):
            a = vs[index]
            chosen = [a, rng.choice(vs[:index]), rng.choice(vs[index + 1 :])]
            chosen.append(rng.choice([s for s in vs if s not in chosen]))
            rng.shuffle(chosen)
            pair = (0, 3) if j < 2 else (2, 1)
            other = [k for k in range(4) if k not in pair]
            rng.shuffle(other)
            opts = [None] * 4
            for k, op in enumerate([*pair, *other]):
                opts[slots[(j % 2 * 2 + k) % 4]] = op
            for side, op in enumerate(pair):
                name = f"{project}-{j}-{side}"
                spec = f"Compare {project} releases numerically by major, minor, then patch. Return True exactly when the supplied version {WORDS[op]} {a}."
                for i, v in enumerate(chosen):
                    yield dict(
                        uid=f"{name}-{i}",
                        project=project,
                        anchor=a,
                        task=name,
                        side=side,
                        spec=spec,
                        call=f"f({v!r})",
                        value=v,
                        options="".join(map(str, opts)),
                        op=op,
                    )


def choices(r):
    return "\n".join(
        f"{letter}. version {SYMBOLS[int(k)]} {r['anchor']}"
        for letter, k in zip("ABCD", r["options"])
    )
