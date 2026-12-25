"""Cluster jackknife paired comparisons. Pair counts never set the SE."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import t

from crossover.analysis import checks, combined, features, policies
from crossover.design import priority, top
from crossover.models import MODELS, P
from followup.analysis import fit
from followup.predicates import panel


def leave_one(v, pairs, clusters):
    labels, ix = np.unique(clusters, return_inverse=True)
    a, b = ix[pairs].T
    # Subtract each incident edge once, including edges internal to a cluster.
    inc = np.r_[a, b[b != a]]
    values = np.r_[v, v[b != a]]
    n = len(v) - np.bincount(inc, minlength=len(labels))
    if (n == 0).any():
        return np.full(len(labels), np.nan)
    return (v.sum() - np.bincount(inc, weights=values, minlength=len(labels))) / n


def summarize(v, pairs, meta, source):
    v = np.asarray(v, float)
    result = {"mean": v.mean(), "clusters": meta.cluster.nunique()}
    if source in ("controlled", "algorithms"):
        deletions = leave_one(v, pairs, meta.cluster)
        n = len(deletions)
        se = np.sqrt((n - 1) / n * ((deletions - deletions.mean()) ** 2).sum())
        width = t.ppf(0.975, n - 1) * se
        result.update(lo=v.mean() - width, hi=v.mean() + width)
        if source == "controlled":
            domains = leave_one(v, pairs, meta.domain)
            result.update(domain_min=domains.min(), domain_max=domains.max())
    return result


def compare(source, d, scores, bank):
    y = d.gold.to_numpy().reshape(-1, 4)
    meta = d.iloc[::4]
    pairs = np.array(list(combinations(range(len(meta)), 2)))
    if not len(pairs):
        return
    i, j = pairs.T
    gold = np.array([r["gold"] for r in panel()]).reshape(-1, 4)
    by = {}
    err = {}
    change = {}
    for key, x in scores.items():
        err[key] = (x > 0) != y
        b = bank[key]
        clf = fit(features(b), ((b > 0) != gold).ravel())
        risk = clf.predict_proba(features(x))[:, 1].reshape(-1, 4)
        g = policies(x, err[key], risk, pairs)
        by[key] = g

        def pooled(a):
            return np.hstack([a[i], a[j]])

        change[key] = top(pooled(priority(x, "signed")), 2) - top(
            pooled(priority(x, "local")), 2
        )
        for k in ["delta", "allocation", "ranking", "quota_delta", "gate", "direct"]:
            yield {
                "source": source,
                "contrast": key,
                "metric": k,
                **summarize(g[k], pairs, meta, source),
            }
        for k in ["local", "raw", "signed", "direct"]:
            yield {
                "source": source,
                "contrast": key,
                "metric": "gate_minus_" + k,
                **summarize(g.gate - g[k], pairs, meta, source),
            }
    for a, b in [("llama", "gemma"), ("llama", "little"), ("q15", "q05")]:
        for k in ["delta", "allocation", "ranking", "quota_delta"]:
            yield {
                "source": source,
                "contrast": f"{a}-{b}",
                "metric": k,
                **summarize(by[a][k] - by[b][k], pairs, meta, source),
            }
    a, b = "llama", "gemma"

    def cross(k, l):
        return (change[k] * np.hstack([err[l][i], err[l][j]])).sum(1) / 2

    for k, l in [(a, b), (b, a)]:
        np.testing.assert_allclose(cross(k, k), by[k].delta, atol=1e-10)
        yield {
            "source": source,
            "contrast": k,
            "metric": "other_errors",
            **summarize(cross(k, l), pairs, meta, source),
        }
    v = (cross(a, a) + cross(b, b) - cross(a, b) - cross(b, a)) / 2
    yield {
        "source": source,
        "contrast": "both",
        "metric": "alignment",
        **summarize(v, pairs, meta, source),
    }


def main():
    frame = combined("frame.csv", "exercism.csv")
    bank = {
        k: pd.read_csv(P / f"bank_{k}.csv").score.to_numpy().reshape(-1, 4)
        for k in MODELS
    }
    x = {
        k: checks(frame, combined(f"test_{k}.csv", f"supplement_{k}.csv"))
        for k in MODELS
    }
    rows = []
    for source, d in frame.groupby("source", sort=False):
        rows.extend(
            compare(source, d, {k: v[d.index[::4] // 4] for k, v in x.items()}, bank)
        )
    result = pd.DataFrame(rows)
    result.to_csv(P / "contrasts.csv", index=False, float_format="%.10g")
    print(
        result[
            (result.source == "controlled")
            & result.contrast.isin(["llama-gemma", "both"])
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
