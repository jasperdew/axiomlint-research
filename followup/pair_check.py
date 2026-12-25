"""One trusted evaluation of a complementary pair, or two individual reviews."""

import numpy as np
import pandas as pd

from followup.analysis import MODELS, P, weights
from followup.predicates import panel


def rules(scores):
    """No labels. One shared input to check in both orientations."""
    conflict = (scores[0] > 0) == (scores[1] > 0)
    weak = weights(-abs(scores).min(axis=0), 1)
    return {
        "uniform": np.full(scores.shape[1], 1 / scores.shape[1]),
        "original": weights(-abs(scores[0]), 1),
        "weakest": weak,
        "conflict": conflict / conflict.sum() if conflict.any() else weak,
    }


def lower_bound(answers, review):
    """Sharp lower bound on expected errors left under marginal review probabilities."""
    conflicts = answers[0] == answers[1]
    return (1 - review.max(axis=0))[conflicts].sum()


def evaluate(scores, labels):
    answers = scores > 0
    assert (labels.sum(axis=0) == 1).all()
    err = answers != labels
    count = err.sum(axis=0)
    signed = np.where(answers, 1, -1) * (scores.mean(axis=1, keepdims=True) - scores)
    review = np.array([weights(row, 1) for row in signed])
    residual = ((1 - review) * err).sum()
    bound = lower_bound(answers, review)
    conflicts = (answers[0] == answers[1]).sum()
    assert residual + 1e-8 >= bound >= max(0, conflicts - 2) - 1e-8
    for name, w in rules(scores).items():
        yield {
            "rule": name,
            "hit": w @ (count > 0),
            "found": w @ count,
            "original": w @ err[0],
            "left": count.sum() - w @ count,
            "conflicts": conflicts,
            "lower": bound,
            "residual": residual,
        }


def bridge(model, split):
    x = pd.read_csv(P / f"bridge_{split}_{model}.csv")
    d = pd.read_csv(P / f"{split}.csv")
    df = d.merge(x, on="fingerprint", validate="one_to_one")
    assert len(d) == len(df) == len(x)
    assert np.isfinite(df[["base", "opposite"]]).all().all()
    return df


def agreement(model, split):
    x = bridge(model, split)
    old = (
        pd.read_csv(P / f"{split}_{model}.csv")
        .set_index("fingerprint")
        .loc[x.fingerprint]
    )
    a = old.base.to_numpy()
    b = x.base.to_numpy()
    np.testing.assert_array_equal(old.base_tokens, x.base_tokens)
    return {
        "model": model,
        "split": split,
        "n": len(x),
        "changed": ((a > 0) != (b > 0)).sum(),
        "mae": abs(a - b).mean(),
        "correlation": np.corrcoef(a, b)[0, 1],
        "original_ties": (b == 0).sum(),
        "opposite_ties": (x.opposite == 0).sum(),
    }


def pairs(model, source):
    if source == "fixed":
        d = pd.read_csv(P / f"fixed_{model}.csv")
        src = pd.DataFrame(panel())
        pd.testing.assert_frame_equal(src, d[src.columns])
        for (f, v), a in d.groupby(["project", "variant"]):
            b = a.sort_values(["reverse", "item"])
            yield f, v, b.base.to_numpy().reshape(2, 4), b.gold.to_numpy().reshape(2, 4)
    elif source == "validation":
        d = bridge(model, source)
        for (f, v), a in d.groupby(["project", "task"]):
            if len(a) < 2:
                continue
            y = a.gold.to_numpy()
            yield f, v, a[["base", "opposite"]].to_numpy().T, np.stack([y, 1 - y])
    else:
        d = pd.read_csv(P.parent / "research" / f"{model}_syntax.csv")
        for task, a in d[d.corpus == source].groupby("task"):
            y = a.gold.to_numpy()
            yield (
                task,
                0,
                a[["positive", "negative"]].to_numpy().T,
                np.stack([y, 1 - y]),
            )


def study(model, source, comparator=None):
    records = []
    for family, variant, scores, labels in pairs(model, source):
        for r in evaluate(scores, labels):
            records.append(
                dict(model=model, source=source, family=family, variant=variant, **r)
            )
    a = pd.DataFrame(records)
    units = a[a.rule == "conflict"]
    event = units.residual > 1e-8
    rows = []
    for rule, flag in [
        ("always", units.conflicts >= 0),
        ("three", units.conflicts >= 3),
        ("sharp", units.lower > 1e-8),
    ]:
        rows.append(
            {
                "model": model,
                "source": source,
                "rule": rule,
                "n": len(units),
                "events": event.sum(),
                "flags": flag.sum(),
                "false": (flag & ~event).sum(),
                "missed": (~flag & event).sum(),
                "precision": event[flag].mean(),
                "coverage": flag.mean(),
                "recall": flag[event].mean(),
            }
        )
    cols = ["hit", "found", "original", "left"]
    groups = a.groupby(["rule", "family"])[cols].mean()
    if comparator is None:
        comparator = "original" if source == "validation" else "weakest"
    base = groups.loc[comparator]
    sizes = units.groupby("family").size().loc[base.index].to_numpy()
    n = len(base)
    draws = np.random.default_rng(10881).multinomial(n, [1 / n] * n, 20000) / n
    draws *= sizes
    draws /= draws.sum(axis=1, keepdims=True)
    summary = []
    for rule, g in groups.groupby(level="rule"):
        x = g.loc[rule]
        delta = (x - base).to_numpy()
        lo, hi = np.quantile(draws @ delta, [0.025, 0.975], axis=0)
        for i, col in enumerate(cols):
            summary.append(
                {
                    "model": model,
                    "source": source,
                    "rule": rule,
                    "metric": col,
                    "n": len(units),
                    "families": n,
                    "comparator": comparator,
                    "mean": np.average(x[col], weights=sizes),
                    "delta": np.average(delta[:, i], weights=sizes),
                    "lo": lo[i],
                    "hi": hi[i],
                }
            )
    return records, rows, summary


if __name__ == "__main__":
    pd.DataFrame(
        [agreement(m, s) for m in MODELS for s in ("dev", "validation")]
    ).to_csv(P / "bridge_agreement.csv", index=False, float_format="%.10g")
    panels = [(m, s) for m in MODELS for s in ("fixed", "validation")]
    # Historical syntax data were already observed. Their analysis is exploratory.
    panels += [(m, s) for m in ["model", "smol"] for s in ["mbpp", "he"]]
    result = list(zip(*(study(m, s) for m, s in panels)))
    for key, tables in zip(["checks", "alarms", "yield"], result):
        d = pd.DataFrame([row for chunk in tables for row in chunk])
        d.to_csv(P / f"pair_{key}.csv", index=False, float_format="%.10g")
        if key == "alarms":
            print(d.round(3).to_string(index=False))
        if key == "yield":
            print(d[d.rule == "conflict"].round(3).to_string(index=False))

    # Post hoc sensitivity. Switch comparator for each panel without changing the
    # pool, sampling weights or the actual choices made by any policy.
    other = []
    for model, source in panels:
        comparator = "weakest" if source == "validation" else "original"
        other.extend(
            r for r in study(model, source, comparator)[2] if r["rule"] == "conflict"
        )
    pd.DataFrame(other).to_csv(
        P / "pair_sensitivity.csv", index=False, float_format="%.10g"
    )
