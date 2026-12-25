"""One review between matching yes/no openings on opposite resolved questions."""

from collections import Counter, defaultdict

import numpy as np

from attribution.panel import write
from disclosure.audit import read
from disclosure.evaluate import boot_weights
from disclosure.tasks import ARMS, KEYS, P


def distance(r):
    # For integers, x >= t is the complement of x <= t-1.
    t = int(r["t"]) - int(str(r["atmost"]) == "False")
    low = int(r["a"]) + int(r["lo"])
    high = int(r["a"]) + int(r["hi"])
    if t >= high:
        return t - high + 1
    assert t < low
    return low - t


def compare(pair):
    assert sorted(r["gold"] for r in pair) == ["no", "yes"]
    if any(not r["opening"] for r in pair):
        return dict(status="missing")
    wrong = [r for r in pair if r["opening"] != r["gold"]]
    if len(wrong) != 1:
        return dict(status="both_wrong" if wrong else "both_right")
    a, b = sorted(pair, key=lambda r: r["opening"] == r["gold"])
    assert a["opening"] == b["opening"]
    x, y = (r["label"] == "mixed" for r in (a, b))
    status = (
        ("both_warn" if x else "silent")
        if x == y
        else ("wrong_only" if x else "right_only")
    )

    def hit(f):
        return 0.5 if f(a) == f(b) else float(f(a) < f(b))

    values = dict(status=status, wrong_uid=a["uid"], warning=(1 + x - y) / 2)
    if a["arm"] == "plain":
        score = hit(lambda r: abs(float(r["score"])))
        gap = hit(distance)
        values.update(
            contrast=score,
            distance=gap,
            vs_warning=score - values["warning"],
            vs_distance=score - gap,
        )
    return values


def summarize(rows, weights):
    tally = Counter(r["status"] for r in rows)
    stats = {
        k: tally[k]
        for k in (
            "missing",
            "both_right",
            "both_wrong",
            "wrong_only",
            "right_only",
            "both_warn",
            "silent",
        )
    }
    eligible = [r for r in rows if "warning" in r]
    index = np.array([r["scenario"] for r in eligible], dtype=int)
    n = len(eligible)
    stats.update(pairs=len(rows), eligible=n, scenarios=len(set(index)))
    assert sum(tally.values()) == len(rows) == 128
    denom = weights @ np.bincount(index, minlength=64)
    for name in ("warning", "contrast", "distance", "vs_warning", "vs_distance"):
        mean = lo = hi = ""
        if n and name in eligible[0]:
            values = [r[name] for r in eligible]
            mean = np.mean(values)
            if stats["scenarios"] >= 2 and np.all(denom > 0):
                num = weights @ np.bincount(index, weights=values, minlength=64)
                lo, hi = np.quantile(num / denom, [0.025, 0.975])
        stats.update({name: mean, name + "_lo": lo, name + "_hi": hi})
    return stats


def main():
    grouped = defaultdict(list)
    for r in read(P / "items.csv"):
        if r["arm"] in ARMS and r["gold"] != "unknown":
            grouped[r["model"], r["arm"], int(r["scenario"]), r["lang"]].append(r)
    assert len(grouped) == 768
    archive = []
    summary = []
    w = boot_weights()
    for k in KEYS:
        for arm in ARMS:
            rows = [
                dict(model=k, arm=arm, scenario=i, lang=lang, **compare(pair))
                for (author, condition, i, lang), pair in grouped.items()
                if author == k and condition == arm
            ]
            summary.append(dict(model=k, arm=arm, **summarize(rows, w)))
            archive += rows
    fields = list(dict.fromkeys(k for r in archive for k in r))
    write(P / "pair_items.csv", [{k: r.get(k, "") for k in fields} for r in archive])
    write(P / "pairs.csv", summary)


if __name__ == "__main__":
    main()
