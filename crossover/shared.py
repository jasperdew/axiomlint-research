"""Exploratory common-competitor stress test with progressively stricter overlap."""

import numpy as np
import pandas as pd

from crossover.analysis import ci, combined, conditional
from crossover.design import match, seats
from crossover.models import P


def main():
    frame = combined("frame.csv", "exercism.csv")
    models = ["llama", "gemma"]
    pools, all_scores = [], []
    for key in models:
        b = pd.read_csv(P / f"bank_{key}.csv").score.to_numpy().reshape(-1, 4)
        scale = np.median(abs(b))
        pools.append(b[match(b)[1]] / scale)
        measured = combined(f"test_{key}.csv", f"supplement_{key}.csv")
        assert measured.uid.equals(frame.uid)
        all_scores.append(measured.score.to_numpy().reshape(-1, 4) / scale)
    z = np.vstack(pools)
    rows = []
    for source in ["controlled", "algorithms"]:
        d = frame[frame.source == source]
        meta = d.iloc[::4]
        y = d.gold.to_numpy().reshape(-1, 4)
        x = [v[d.index[::4] // 4] for v in all_scores]
        err = [(v > 0) != y for v in x]
        shifts = []
        for a in x:
            local = seats(a, z, "local") - seats(a, abs(z), "local")
            np.testing.assert_array_equal(local, 0)
            change = seats(a, z, "signed") - seats(a, abs(z), "signed")
            assert change.min() >= -1e-10
            shifts.append(change.mean(1))
        for mode in ("common_suites", "same_items"):
            contrast = []
            for j in range(2):
                wrong = err[j] if mode == "common_suites" else err[0] & err[1]
                correct = ~err[j] if mode == "common_suites" else ~(err[0] | err[1])
                contrast.append(
                    conditional(shifts[j], wrong) - conditional(shifts[j], correct)
                )
            q = pd.DataFrame(
                dict(
                    cluster=meta.cluster.to_numpy(),
                    llama=contrast[0],
                    gemma=contrast[1],
                )
            ).dropna()
            avg = q.groupby("cluster").mean()
            v, lo, hi = ci(avg.llama - avg.gemma)
            rows.append(
                dict(
                    source=source,
                    overlap=mode,
                    suites=len(q),
                    clusters=len(avg),
                    competitors=len(z),
                    llama=avg.llama.mean(),
                    gemma=avg.gemma.mean(),
                    gap=v,
                    lo=lo,
                    hi=hi,
                )
            )
    result = pd.DataFrame(rows)
    print(result.round(4).to_string(index=False))
    result.to_csv(P / "shared.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
