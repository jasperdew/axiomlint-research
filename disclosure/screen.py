"""Descriptive replay of old requests, which are not confidence reports."""

import csv
from pathlib import Path

from attribution.panel import write

P = Path(__file__).parent


def screen():
    with (P.parent / "delegation/items.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for key in ("llama", "q15"):
        group = [r for r in rows if r["model"] == key]
        assert len(group) == 512
        err = [(float(r["direct"]) > 0) != int(r["gold"]) for r in group]
        ask = [float(r["request"]) > 0 for r in group]
        n = sum(ask)
        tp = sum(e and a for e, a in zip(err, ask))

        def hits(k, err=err, group=group):
            return sum(e * float(r["weight_" + k]) for e, r in zip(err, group))

        out.append(
            dict(
                model=key,
                calls=len(err),
                errors=sum(err),
                requested=n,
                flagged_errors=tp,
                missed=sum(err) - tp,
                false_alarms=n - tp,
                recall=tp / sum(err),
                error_if_ask=tp / n if n else "",
                error_if_silent=(sum(err) - tp) / (512 - n) if n != 512 else "",
                ask_hits=hits("explicit"),
                margin_hits=hits("margin"),
            )
        )
    return out


if __name__ == "__main__":
    result = screen()
    go = all(r["errors"] >= 0.2 * r["calls"] for r in result) and any(
        r["requested"] in (0, r["calls"]) or r["recall"] <= 0.9 for r in result
    )
    write(P / "screen.csv", result)
    print("advance" if go else "stop")
