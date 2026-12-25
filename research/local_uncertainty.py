"""Reproduce the 25 December paired comparison using only archived scores."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "local_uncertainty.csv"


def hits(scores, errors):
    """Expected mistakes in the top quarter under uniform tie breaking."""
    k = len(scores) // 4
    if not k:
        raise ValueError("A positive review budget is required")
    cutoff = np.partition(scores, -k)[-k]
    above = scores > cutoff
    return errors[above].sum() + (k - above.sum()) * errors[scores == cutoff].mean()


def rankings(s, task):
    if not np.isfinite(s).all():
        raise ValueError("Non-finite score")
    signed = (s - s.groupby(task).transform("mean")) * (1 - 2 * (s > 0).astype(int))
    local = abs(s).groupby(task).transform("mean") - abs(s)
    return np.stack([-abs(s), local, signed])


def compare(g):
    g = g.sort_values(["task", "item"]).reset_index(drop=True)
    s = g.anonymous
    pred = s > 0
    err = (pred != g.gold).to_numpy()
    scores = rankings(s, g.task)
    same = pred.groupby(g.task).transform("nunique") == 1
    np.testing.assert_allclose(scores[1, same], scores[2, same], atol=1e-12)
    groups = list(g.groupby("task").indices.values())
    rng = np.random.default_rng(10881)
    delta = []
    for _ in range(10_000):
        ix = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        local, signed = (hits(x[ix], err[ix]) for x in scores[1:])
        delta.append(100 * (signed - local) / (len(ix) // 4))
    lower, upper = np.percentile(delta, [2.5, 97.5])
    raw, local, signed = (hits(x, err) for x in scores)
    budget = len(g) // 4
    return dict(functions=len(groups), constant_predictions=g.task[same].nunique(),
                budget=budget, raw_hits=raw, local_hits=local, signed_hits=signed,
                gain_pp=100 * (signed - local) / budget, lo_pp=lower, hi_pp=upper)


def results():
    rows = []
    for model in ["model", "smol"]:
        table = pd.read_csv(HERE / f"{model}_controls.csv")
        for corpus, g in table.groupby("corpus"):
            rows.append(dict(model=model, corpus=corpus, **compare(g)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the stored table")
    args = parser.parse_args()
    table = results()
    if args.check:
        pd.testing.assert_frame_equal(table, pd.read_csv(REFERENCE), atol=1e-6, rtol=0)
    print(table.to_csv(index=False, float_format="%.8f"), end="")
