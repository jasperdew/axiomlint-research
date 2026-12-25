"""A6 balance check. Never include a real allocation key in a public release."""

import csv
from pathlib import Path
import random

HERE = Path(__file__).parent
METHODS = ["raw", "local", "signed", "random"]


def schedule(seed, blocks=1):
    rng = random.Random(seed)
    rows = []
    for block in range(blocks):
        names = METHODS.copy()
        rng.shuffle(names)
        packs = list(range(4))
        rng.shuffle(packs)
        participants = list(range(16))
        rng.shuffle(participants)
        # Cross every method order with every pack order within a block.
        for i in range(4):
            for j in range(4):
                person = 16 * block + participants.pop()
                for period, delta in enumerate([0, 1, 3, 2]):
                    rows.append(
                        dict(
                            person=person,
                            period=period + 1,
                            pack=f"{block}-{packs[(j + delta) % 4]}",
                            policy=names[(i + delta) % 4],
                        )
                    )
    return sorted(rows, key=lambda r: (r["person"], r["period"]))


if __name__ == "__main__":
    rows = schedule(10881)
    with (HERE / "synthetic_design.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
