"""Fresh Gemma mapping-by-order extension. Generate the same calls for each cell."""

import numpy as np
import pandas as pd

from attribution.evaluate import summarize
from attribution.forecast import save
from attribution.panel import P, compact, digest, programs


def panel():
    history = (set(), set())
    old = list(programs(history=history))
    new = list(programs(906173, 192, history))
    assert len(new) == 768
    for i in [4, 5]:
        assert not {x[i] for x in new}.intersection(x[i] for x in old)
    return new


def inputs(mapping):
    a, b = ("True", "False") if mapping == "normal" else ("False", "True")
    yes = f"If the condition holds, return {a}."
    no = f"If the condition fails, return {b}."
    out = []
    for _, _, _, _, spec, call, _ in panel():
        rule = spec.replace(
            "For integers x,y,z return True iff ",
            "For integers x,y,z the condition is: ",
        )
        out.append(
            dict(
                uid=digest(compact([spec, call])),
                call=call,
                first=f"{rule} {yes} {no}",
                last=f"{rule} {no} {yes}",
            )
        )
    return out


def evaluate():
    data = panel()
    uid = [r["uid"] for r in inputs("normal")]
    y = np.array([r[-1] for r in data], bool).reshape(-1, 4)
    t = pd.DataFrame(
        dict(uid=uid, task=[r[2] for r in data], truth=y.ravel().astype(int))
    )
    scores = {}
    for mapping in ["normal", "inverse"]:
        s = pd.read_csv(P / f"{mapping}.csv", float_precision="round_trip")
        assert list(s.uid) == uid
        for cond in ["first", "last"]:
            k = mapping + "_" + cond
            t[k] = s[cond]
            scores[k] = s[cond].to_numpy().reshape(-1, 4)
    invariant = np.stack(list(scores.values())).min(0) > 0
    metrics = []

    def record(name, v):
        metrics.append(dict(metric=name, **summarize(v, np.arange(len(y)), len(y))))

    def rank(name, x, use):
        stat = []
        for a, b, mask in zip(y, x, use):
            if a[mask].any() and (~a[mask]).any():
                diff = b[a & mask][:, None] - b[~a & mask][None, :]
                stat.append(((diff > 0) + 0.5 * (diff == 0)).mean())
            else:
                stat.append(np.nan)
        record(name, stat)

    all_calls = np.ones_like(y)
    for k, v in scores.items():
        rank("rank_" + k, v, all_calls)
        record("true_" + k, (v > 0).mean(1))
        record(
            "accuracy_" + k, ((v > 0) == (y if k.startswith("normal") else ~y)).mean(1)
        )
    delta = []
    for order in ["first", "last"]:
        a, b = scores["normal_" + order], scores["inverse_" + order]
        delta.append(a - b)
        rank("contrast_" + order, a - b, all_calls)
        record("joint_" + order, (((a > 0) == y) & ((b > 0) != y)).mean(1))
    d = np.mean(delta, axis=0)
    rank("contrast", d, all_calls)
    rank("contrast_constant_true", d, invariant)
    record("all_true", invariant.mean(1))
    record("strict_sign", ((d * np.where(y, 1, -1)) > 0).mean(1))
    record("sign_ties", (d == 0).mean(1))
    t["contrast"] = d.ravel()
    t["constant_true"] = invariant.ravel()
    save(t, "polarity_items.csv")
    save(pd.DataFrame(metrics), "polarity_summary.csv")


if __name__ == "__main__":
    evaluate()
