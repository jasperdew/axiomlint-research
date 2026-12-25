"""Post hoc tests of common support and three-way accounting. No new fitting."""

from itertools import combinations, permutations, product

import numpy as np
import pandas as pd

from crossover.analysis import ci, combined
from crossover.contrasts import summarize
from crossover.design import priority, top
from crossover.models import P


def split_gap(values):
    """Average each switch's contribution over the six orders of replacement."""
    out = []
    for order in permutations(range(3)):
        flags = [0] * 3
        v = values[tuple(flags)]
        terms = {}
        for i in order:
            flags[i] = 1
            w = values[tuple(flags)]
            terms[i] = w - v
            v = w
        out.append([terms[i] for i in range(3)])
    parts = np.mean(out, axis=0)
    np.testing.assert_allclose(
        parts.sum(0), values[(1, 1, 1)] - values[(0, 0, 0)], atol=1e-10
    )
    return parts


def factorial(x, y, pairs):
    i, j = pairs.T

    def pool(v):
        return np.hstack([v[i], v[j]])

    bad = [pool((a > 0) != y) for a in x]
    outcomes = {}
    for sign, mag in product(range(2), repeat=2):
        a = np.where(x[sign] > 0, 1, -1) * abs(x[mag])
        delta = top(pool(priority(a, "signed")), 2) - top(pool(priority(a, "local")), 2)
        for e in range(2):
            outcomes[sign, mag, e] = (delta * bad[e]).sum(1) / 2
    return outcomes


def main():
    frame = combined("frame.csv", "exercism.csv")
    scores = [
        combined(f"test_{m}.csv", f"supplement_{m}.csv") for m in ("gemma", "llama")
    ]
    assert all(t.uid.equals(frame.uid) and not t.score.eq(0).any() for t in scores)
    units = pd.read_csv(P / "units.csv")
    rows = []
    for source in ["controlled", "algorithms"]:
        d = frame[frame.source == source]
        x = [a.score.loc[d.index].to_numpy().reshape(-1, 4) for a in scores]
        y = d.gold.to_numpy().reshape(-1, 4)
        meta = d.iloc[::4]
        pairs = np.array(list(combinations(range(len(meta)), 2)))
        results = factorial(x, y, pairs)
        for name, v in zip(
            ["sign_partition", "magnitude", "error_map"], split_gap(results)
        ):
            rows.append(
                dict(source=source, metric=name, **summarize(v, pairs, meta, source))
            )
        for k, v in results.items():
            rows.append(
                dict(
                    source=source,
                    metric="cell_" + "".join(map(str, k)),
                    **summarize(v, pairs, meta, source),
                )
            )
        for outcome in ("specificity", "error_shift", "correct_shift"):
            q = (
                units[(units.source == source) & units.model.isin(["llama", "gemma"])]
                .pivot(index=["cluster", "task"], columns="model", values=outcome)
                .dropna()
            )
            diff = (q.llama - q.gemma).groupby(level="cluster").mean()
            mean, lo, hi = ci(diff)
            rows.append(
                dict(
                    source=source,
                    metric="shared_" + outcome,
                    mean=mean,
                    lo=lo,
                    hi=hi,
                    clusters=len(diff),
                    suites=len(q),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(P / "diagnostics.csv", index=False, float_format="%.10g")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
