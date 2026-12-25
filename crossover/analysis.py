"""Frozen crossover statistics. Cache raw scores once, vary only the scheduler."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from crossover.design import match, priority, seats, top
from crossover.models import MODELS, P
from followup.analysis import fit
from followup.predicates import panel


def checks(d, score):
    assert d.uid.tolist() == score.uid.tolist() and d.uid.is_unique
    assert np.isfinite(score.score).all() and (score.tokens > 0).all()
    return score.score.to_numpy().reshape(-1, 4)


def features(x):
    cols = [priority(x, m) for m in ("raw", "local", "signed")]
    cols.append((x > 0).astype(float))
    for v in (abs(np.where(x > 0, 1, -1).mean(1)), x.std(1)):
        cols.append(np.broadcast_to(v[:, None], x.shape))
    return np.stack(cols, axis=2).reshape(-1, 6)


def ci(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return (np.nan,) * 3
    w = np.random.default_rng(314159).multinomial(
        len(v), np.full(len(v), 1 / len(v)), 20000
    )
    return (v.mean(), *np.quantile(w @ v / len(v), [0.025, 0.975]))


def conditional(v, mask):
    return np.divide(
        (v * mask).sum(-1),
        mask.sum(-1),
        where=mask.sum(-1) > 0,
        out=np.full(len(mask), np.nan),
    )


def intervention(meta, x, err, bank, model, source):
    u, m, d = match(bank)
    record = dict(
        model=model,
        source=source,
        suites=len(x),
        errors=int(err.sum()),
        eligible=int(err.any(1).sum()),
        pairs=len(u),
        distance=d.mean() if len(d) else np.nan,
        eligible_clusters=meta.cluster[err.any(1)].nunique(),
    )
    if not len(u):
        return record, [], [], []
    pool = bank[np.r_[u, m]]
    signed = seats(x, pool, "signed")
    local = seats(x, pool, "local")
    diff = signed - local
    quota = seats(x, pool, "signed", True) - seats(x, pool, "local", True)
    assert np.all(quota == quota[:, :1])
    if not (x == 0).any() and not (pool == 0).any():
        np.testing.assert_array_equal(signed, seats(-x, -pool, "signed"))
    n = len(u)
    shift = (diff[:, n:] - diff[:, :n]).mean(1)
    synthetic = (signed[:, n:] - seats(x, abs(pool[n:]), "signed")).mean(1)
    # Making all competing signs equal maximizes competitor priority.
    assert synthetic.min() >= -1e-10
    q = meta[["task", "cluster", "domain"]].copy().reset_index(drop=True)
    q["model"] = model
    q["source"] = source
    q["wrong"] = err.sum(1)
    q["error_shift"] = conditional(shift, err)
    q["correct_shift"] = conditional(shift, ~err)
    q["specificity"] = q.error_shift - q.correct_shift
    q["forced"] = conditional(synthetic, err)
    q["fixed_shift"] = conditional(quota[:, -1] - quota[:, 0], err)
    q["local_shift"] = conditional((local[:, n:] - local[:, :n]).mean(1), err)
    q["signed_shift"] = conditional((signed[:, n:] - signed[:, :n]).mean(1), err)
    effect = (diff * err[:, None, :]).sum(2)
    q["reversal"] = np.where(
        err.any(1),
        ((effect.min(1) < -1e-9) & (effect.max(1) > 1e-9)).astype(float),
        np.nan,
    )
    q["unanimous"] = conditional(diff[:, :n].mean(1), err)
    q["mixed"] = conditional(diff[:, n:].mean(1), err)
    for col in [
        "error_shift",
        "correct_shift",
        "specificity",
        "forced",
        "fixed_shift",
        "local_shift",
        "signed_shift",
        "reversal",
        "unanimous",
        "mixed",
    ]:
        a = q.groupby("cluster")[col].mean().dropna()
        record[col + "_n"] = len(a)
        record[col], record[col + "_lo"], record[col + "_hi"] = ci(a)
    record["passes"] = (
        bool(
            len(u) >= 12
            and record["eligible_clusters"] >= 30
            and record["error_shift"] >= 0.05
            and record["error_shift_lo"] > 0
        )
        if source == "controlled"
        else None
    )
    delete = []
    if source == "controlled":
        for key in sorted(q.domain.unique()):
            g = q[q.domain != key].groupby("cluster")
            delete.append(
                dict(
                    model=model,
                    omitted=key,
                    error_shift=g.error_shift.mean().mean(),
                    specificity=g.specificity.mean().mean(),
                )
            )
    links = (
        [dict(model=model, u=i, m=j, distance=v) for i, j, v in zip(u, m, d)]
        if source == "controlled"
        else []
    )
    return record, q.to_dict("records"), links, delete


def fill(allocation, ranking):
    """Expected inclusion with two total seats and uniform cutoff ties."""
    threshold = np.partition(allocation, -2, axis=1)[:, -2, None]
    tied = allocation == threshold
    sure = allocation > threshold
    n = tied.sum(1)
    seats = top(allocation, 2)
    pieces = []
    for sl in [slice(0, 4), slice(4, 8)]:
        m = tied[:, sl].sum(1)
        p2 = np.where(
            sure.any(1),
            sure[:, sl].sum(1) * m / n,
            m * (m - 1) / np.maximum(1, n * (n - 1)),
        )
        p1 = seats[:, sl].sum(1) - 2 * p2
        pieces.append(
            p1[:, None] * top(ranking[:, sl], 1) + p2[:, None] * top(ranking[:, sl], 2)
        )
    return np.hstack(pieces)


def policies(x, err, risk, pairs):
    i, j = pairs.T

    def join(v):
        return np.hstack([v[i], v[j]])

    bad = join(err)

    def hits(w):
        return (bad * w).sum(1) / 2

    l, s, r = [join(priority(x, k)) for k in ["local", "signed", "raw"]]
    wl, ws = top(l, 2), top(s, 2)
    yl, ys = hits(wl), hits(ws)
    within = hits(fill(l, s))
    across = hits(fill(s, l))
    allocation = ((across - yl) + (ys - within)) / 2
    fixed_l = hits(join(top(priority(x, "local"), 1)))
    fixed_s = hits(join(top(priority(x, "signed"), 1)))
    expected = ((wl - ws) * join(risk)).sum(1)
    choose = expected < 0
    gate = np.where(choose, ys, yl)
    return pd.DataFrame(
        dict(
            random=bad.mean(1),
            raw=hits(top(r, 2)),
            local=yl,
            signed=ys,
            delta=ys - yl,
            allocation=allocation,
            ranking=ys - yl - allocation,
            signed_allocation=across,
            signed_ranking=within,
            quota_local=fixed_l,
            quota_signed=fixed_s,
            quota_delta=fixed_s - fixed_l,
            gate=gate,
            direct=hits(top(join(risk), 2)),
            use_signed=choose,
            gate_harm=gate < yl - 1e-9,
            gate_help=gate > yl + 1e-9,
            loss_score=expected,
        )
    )


def paired_tables(x, err, risk, model, source):
    n = len(x)
    if n < 2:
        return {}, [], None
    pairs = np.array(list(combinations(range(n), 2)))
    g = policies(x, err, risk, pairs)
    record = dict(
        model=model,
        source=source,
        suites=n,
        pools=len(g),
        **g.drop(columns="loss_score").mean().to_dict(),
    )
    bad = g.delta < -1e-9
    record["loss_rate"] = bad.mean()
    record["loss_auc"] = (
        roc_auc_score(bad, g.loss_score) if bad.nunique() == 2 else np.nan
    )
    record["vs_fixed"] = record["gate"] - max(record[k] for k in ("local", "signed"))
    record["vs_best"] = record["gate"] - max(
        record[k] for k in ("local", "signed", "raw", "direct")
    )
    if source != "controlled":
        return record, [], None
    rng = np.random.default_rng(271828)
    lookup = np.zeros((n, n), int)
    lookup[pairs[:, 0], pairs[:, 1]] = np.arange(len(pairs))
    lookup += lookup.T
    draws = np.array([rng.permutation(n) for _ in range(2000)])
    indices = lookup[draws[:, ::2], draws[:, 1::2]]
    result = {}
    for col in ("delta", "quota_delta", "allocation", "ranking"):
        result[col] = g[col].to_numpy()[indices].mean(1)
    assert np.ptp(result["quota_delta"]) < 1e-9
    summaries = []
    for col, v in result.items():
        summaries.append(
            dict(
                model=model,
                metric=col,
                mean=v.mean(),
                minimum=v.min(),
                maximum=v.max(),
                positive=(v > 1e-9).mean(),
                negative=(v < -1e-9).mean(),
                ties=(abs(v) <= 1e-9).mean(),
                p025=np.quantile(v, 0.025),
                p975=np.quantile(v, 0.975),
            )
        )
    return (
        record,
        summaries,
        pd.DataFrame(result).assign(model=model, draw=np.arange(len(draws))),
    )


def combined(first, second):
    return pd.concat(
        [pd.read_csv(P / name) for name in (first, second)], ignore_index=True
    )


def main():
    frame = combined("frame.csv", "exercism.csv")
    assert frame.groupby(["source", "task"]).size().eq(4).all()
    bankrows = pd.DataFrame(panel())
    bankrows["uid"] = bankrows.task + "-" + bankrows["item"].astype(str)
    out = {
        k: []
        for k in [
            "effects",
            "units",
            "matches",
            "omissions",
            "policies",
            "regroup",
            "draws",
        ]
    }
    for model in MODELS:
        bank = checks(bankrows, pd.read_csv(P / f"bank_{model}.csv"))
        bankerr = (bank > 0) != bankrows.gold.to_numpy().reshape(-1, 4)
        scores = checks(frame, combined(f"test_{model}.csv", f"supplement_{model}.csv"))
        classifier = fit(features(bank), bankerr.ravel())
        for source in ["controlled", "algorithms", "exercism", "pypi"]:
            mask = frame.source == source
            d = frame[mask]
            if not len(d):
                continue
            assert np.all(
                d.task.to_numpy().reshape(-1, 4) == d.task.to_numpy()[::4, None]
            )
            x = scores[mask.to_numpy()[::4]]
            err = (x > 0) != d.gold.to_numpy().reshape(-1, 4)
            risk = classifier.predict_proba(features(x))[:, 1].reshape(-1, 4)
            meta = d.iloc[::4].reset_index(drop=True)
            result, q, links, drop = intervention(meta, x, err, bank, model, source)
            out["effects"].append(result)
            out["units"].extend(q)
            out["matches"].extend(links)
            out["omissions"].extend(drop)
            record, summary, draws = paired_tables(x, err, risk, model, source)
            if record:
                out["policies"].append(record)
            out["regroup"].extend(summary)
            if draws is not None:
                out["draws"].extend(draws.to_dict("records"))
    for name, rows in out.items():
        d = pd.DataFrame(rows)
        d.to_csv(P / f"{name}.csv", index=False, float_format="%.10g")
        if name == "effects":
            print(
                d[
                    [
                        "model",
                        "source",
                        "pairs",
                        "eligible_clusters",
                        "error_shift",
                        "error_shift_lo",
                        "error_shift_hi",
                        "specificity",
                        "specificity_lo",
                        "specificity_hi",
                        "passes",
                    ]
                ]
                .round(4)
                .to_string(index=False)
            )


if __name__ == "__main__":
    main()
