"""Frozen A4b analysis. Resample entire predicate families with both orientations."""

import numpy as np
import pandas as pd

from followup.analysis import MODELS, P, data, fit
from followup.challenge import suites
from followup.predicates import panel


def concordance(t, col, w):
    pos = t.missed.to_numpy() == 1
    v = t[col].to_numpy()
    a = v[pos, None] - v[~pos]
    groups = np.eye(24)[t.project]
    p, q = groups[pos], groups[~pos]
    wins = p.T @ ((a > 0) + 0.5 * (a == 0)) @ q
    total = np.outer(p.sum(axis=0), q.sum(axis=0))
    num = (w @ wins * w).sum(1)
    den = (w @ total * w).sum(1)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def analyze(model, d=None):
    if d is None:
        d = pd.read_csv(P / f"fixed_{model}.csv")
    src = pd.DataFrame(panel())
    pd.testing.assert_frame_equal(src, d[src.columns])
    assert len(d) == 576 and np.isfinite(d.base).all()
    tr = suites(data("dev", model))
    d["reword"] = d.base
    t = suites(d)
    cols = ["n", "consensus", "dispersion", "instability", "margin", "gap"]
    t["learned"] = fit(tr[cols], tr.missed).predict_proba(t[cols])[:, 1]
    t["weakest"] = t.task.map((-d.base.abs()).groupby(d.task).max())
    t["reverse"] = t.task.map(d.groupby("task").reverse.first())
    t["variant"] = t.task.map(d.groupby("task").variant.first())
    t["model"] = model
    rows = []
    w = np.vstack(
        [
            np.ones(24),
            np.random.default_rng(10881).multinomial(24, [1 / 24] * 24, 20000),
        ]
    )
    for name, q in [
        ("all", t),
        ("positive", t[t.reverse == 0]),
        ("opposite", t[t.reverse == 1]),
    ]:
        a = concordance(q, "learned", w)
        b = concordance(q, "weakest", w)
        for method, s in [("logistic", a), ("weakest", b), ("difference", a - b)]:
            v = s[1:][np.isfinite(s[1:])]
            lo, hi = np.quantile(v, [0.025, 0.975]) if len(v) else (np.nan, np.nan)
            rows.append(
                {
                    "model": model,
                    "panel": name,
                    "metric": method,
                    "events": q.missed.sum(),
                    "n": len(q),
                    "estimate": s[0],
                    "lo": lo,
                    "hi": hi,
                    "draws": len(v),
                }
            )
    pair = []
    for (family, variant), x in d.groupby(["project", "variant"]):
        y = x.sort_values(["reverse", "item"])
        assert (y.gold.to_numpy().reshape(2, 4).sum(axis=0) == 1).all()
        ans = (y.base > 0).to_numpy().reshape(2, 4)
        same = (ans[0] == ans[1]).sum()
        g = t[(t.project == family) & (t.variant == variant)]
        assert len(g) == 2
        residual = (g.random * 4 - g.top).sum()
        assert residual >= max(0, same - 2) - 1e-10
        pair.append(
            {
                "model": model,
                "project": family,
                "variant": variant,
                "unchanged": same,
                "alarm": int(same >= 3),
                "residual": residual,
                "miss": int(residual > 1e-8),
            }
        )
    return t, rows, pair


if __name__ == "__main__":
    tasks, rows, pairs = zip(*(analyze(m) for m in MODELS))
    for label, table in [
        ("tasks", pd.concat(tasks)),
        ("metrics", pd.DataFrame([row for chunk in rows for row in chunk])),
        ("pairs", pd.DataFrame([row for chunk in pairs for row in chunk])),
    ]:
        table.to_csv(P / f"fixed_{label}.csv", index=False, float_format="%.10g")
        if label == "metrics":
            print(table.to_string(index=False))
        if label == "pairs":
            print(table.groupby("model")[["unchanged", "alarm", "miss"]].sum())
