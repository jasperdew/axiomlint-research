"""Input-identical opposite upload rules. Only project metadata enters the task."""

import json
import random
from datetime import date
from pathlib import Path

from delegation.tasks import OPS, SYMBOLS
from delegation.transfer.tasks import ordinal

P = Path(__file__).parent
WORDS = ("before", "not after", "after", "not before")


def execute(v, a, op):
    return OPS[op](date.fromisoformat(v), date.fromisoformat(a))


def reference(v, a, op):
    diff = ordinal(v) - ordinal(a)
    return (diff < 0, diff <= 0, diff > 0, diff >= 0)[op]


def generate():
    data = json.loads((P / "dates.json").read_text())
    assert list(data) == (P / "projects.txt").read_text().split()
    rng = random.Random(917172)
    for project, record in data.items():
        dates = record["dates"]
        if len(dates) < 8:
            continue
        assert dates == sorted(set(dates))
        slots = rng.sample(range(4), 4)
        for j, pair in enumerate(((0, 3), (2, 1))):
            i = rng.randrange(2, len(dates) - 2)
            anchor = dates[i]
            values = rng.sample(dates[:i], 2) + rng.sample(dates[i + 1 :], 2)
            rng.shuffle(values)
            rest = rng.sample([op for op in range(4) if op not in pair], 2)
            menu = [None] * 4
            for k, op in enumerate([*pair, *rest]):
                menu[slots[(j * 2 + k) % 4]] = op
            for side, op in enumerate(pair):
                task = f"{project}-{j}-{side}"
                spec = f"Return True exactly when the {project} upload date (ISO format) is {WORDS[op]} {anchor}."
                for z, v in enumerate(values):
                    yield dict(
                        uid=f"{task}-{z}",
                        project=project,
                        task=task,
                        side=side,
                        spec=spec,
                        op=op,
                        anchor=anchor,
                        call=f"f({v!r})",
                        value=v,
                        options="".join(map(str, menu)),
                    )


def choices(r):
    return "\n".join(
        f"{letter}. date {SYMBOLS[int(k)]} {r['anchor']}"
        for letter, k in zip("ABCD", r["options"])
    )
