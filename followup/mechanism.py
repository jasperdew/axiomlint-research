"""Exploratory decomposition on already measured data. No model calls."""

from math import comb

import numpy as np
import pandas as pd

from followup.analysis import MODELS, P, data, error, features, weights


def hybrid(tasks, allocation, ranking, k):
    """Allocate top-k slots by one rule and fill them within functions by another.

    For uniform cutoff ties, the number of seats going to a particular function
    follows a hypergeometric distribution shifted by that function's sure seats.
    Only marginal seat distributions are needed for expected hits.
    """
    a, r = np.asarray(allocation), np.asarray(ranking)
    cutoff = np.partition(a, -k)[-k]
    tied = a == cutoff
    n = int(tied.sum())
    draws = k - int((a > cutoff).sum())
    out = np.zeros(len(a))
    for task in np.unique(tasks):
        mask = np.asarray(tasks) == task
        certain = int((mask & (a > cutoff)).sum())
        m = int((mask & tied).sum())
        for j in range(max(0, draws - (n - m)), min(m, draws) + 1):
            if certain + j:
                p = comb(m, j) * comb(n - m, draws - j) / comb(n, draws)
                out[mask] += p * weights(r[mask], certain + j)
    np.testing.assert_allclose(out.sum(), k)
    return out


def decompose(g):
    k = len(g) // 4
    f = features(g[["task", "base"]])
    y = error(g).to_numpy()
    l, s = weights(f.local, k), weights(f.signed, k)
    a = hybrid(g.task, f.signed, f.local, k)
    b = hybrid(g.task, f.local, f.signed, k)
    allocation = ((a - l) + (s - b)) @ y / (2 * k)
    ranking = ((b - l) + (s - a)) @ y / (2 * k)
    delta = (s - l) @ y / k
    assert abs(allocation + ranking - delta) < 1e-10
    return (
        {
            "n": len(g),
            "k": k,
            "delta": delta,
            "allocation": allocation,
            "allocation_first": (a - l) @ y / k,
            "allocation_last": (s - b) @ y / k,
            "within_first": (b - l) @ y / k,
            "within_last": (s - a) @ y / k,
            "uniform_within": (s - l) @ error(g).groupby(g.task).transform("mean") / k,
            "ranking": ranking,
            "cross_errors": (s - l) @ ((g.peer > 0) != g.gold) / k,
            "moved": abs(s - l).sum() / (2 * k),
        },
        f,
        l,
        s,
    )


def main():
    rows, trace = [], []
    for model in MODELS:
        fixed = pd.read_csv(P / f"fixed_{model}.csv")
        other = next(m for m in MODELS if m != model)
        peer = pd.read_csv(P / f"fixed_{other}.csv")
        pd.testing.assert_frame_equal(
            fixed.drop(columns=["base", "tokens"]),
            peer.drop(columns=["base", "tokens"]),
        )
        fixed["peer"] = peer.base
        for split, d, group in [
            ("dev", data("dev", model), "project"),
            ("validation", data("validation", model), "project"),
            ("fixed", fixed, "task"),
        ]:
            for key, g in d.groupby(group):
                if len(g) < 4:
                    continue
                stats, f, l, s = decompose(g)
                rows.append({"model": model, "split": split, "unit": key, **stats})
                if split == "validation":
                    for i, (idx, item) in enumerate(g.iterrows()):
                        trace.append(
                            {
                                "model": model,
                                "project": key,
                                "task": item.task,
                                "example": item.example,
                                "fingerprint": item.fingerprint,
                                "gold": item.gold,
                                "base": item.base,
                                "wrong": int((item.base > 0) != item.gold),
                                "local": f.local.loc[idx],
                                "signed": f.signed.loc[idx],
                                "local_weight": l[i],
                                "signed_weight": s[i],
                            }
                        )
    df = pd.DataFrame(rows)
    for name, d in [("mechanism", df), ("switches", pd.DataFrame(trace))]:
        d.to_csv(P / f"{name}.csv", index=False, float_format="%.10g")
    print(
        df.groupby(["split", "model"])[
            ["delta", "allocation", "ranking", "cross_errors", "moved"]
        ]
        .mean()
        .round(5)
    )
    print(
        df[(df.split == "validation") & (df.moved > 0)].round(5).to_string(index=False)
    )


if __name__ == "__main__":
    main()
