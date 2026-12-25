"""Descriptive transport check of a binary reader-facing risk flag."""

from attribution.panel import write
from disclosure.audit import read
from disclosure.tasks import KEYS, P

ROOT = P.parent / "delegation"


def rates(rows, column):
    assert len(rows) % 4 == 0
    e = [int((float(r["direct"]) > 0) != int(r["gold"])) for r in rows]
    weights = [float(r[column]) for r in rows]
    for i in range(0, len(e), 4):
        assert abs(sum(weights[i : i + 4]) - 1) < 1e-8
        delta = min(abs(float(r["direct"])) for r in rows[i : i + 4])
        assert all(
            (abs(float(r["direct"])) == delta) == (w > 0)
            for r, w in zip(rows[i : i + 4], weights[i : i + 4])
        )
    n = len(rows) // 4
    flagged = sum(x * w for x, w in zip(e, weights))
    return n, sum(e) / len(e), flagged / n, (sum(e) - flagged) / (3 * n)


def loss(observed, p):
    return observed * (1 - p) ** 2 + (1 - observed) * p**2


def compute():
    pilot = read(ROOT / "items.csv")
    transfer = read(ROOT / "transfer/items_2.csv")
    panels = [
        (d, [r for r in transfer if r["domain"] == d], "pick_margin")
        for d in ("unicode", "path", "date")
    ]
    panels.extend(
        (d, read(ROOT / d / "items.csv"), "pick_own") for d in ("releases", "history")
    )
    out = []
    for key in KEYS:
        _, avg, high, low = rates(
            [r for r in pilot if r["model"] == key], "weight_margin"
        )
        for d, data, column in panels:
            n, actual, risk, rest = rates(
                [r for r in data if r["model"] == key], column
            )
            display = 0.25 * loss(risk, high) + 0.75 * loss(rest, low)
            constant = loss(actual, avg)
            out.append(
                dict(
                    model=key,
                    panel=d,
                    suites=n,
                    forecast_flagged=high,
                    forecast_other=low,
                    forecast_constant=avg,
                    observed_flagged=risk,
                    observed_other=rest,
                    observed_all=actual,
                    separation=risk - rest,
                    gap_flagged=risk - high,
                    gap_other=rest - low,
                    brier=display,
                    baseline=constant,
                    delta=display - constant,
                )
            )
    return out


if __name__ == "__main__":
    write(P / "display.csv", compute())
