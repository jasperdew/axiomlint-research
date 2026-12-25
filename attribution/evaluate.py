"""Join bound forecasts to labels, then resample whole blocks within each panel."""

import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from attribution.forecast import EPS, MAPS, coefficients, pool, save, scores, worlds
from attribution.panel import MODELS, P
from crossover.design import top


def verify_digest():
    for line in (P / "predictions.sha256").read_text().splitlines():
        sha, name = line.split()
        assert hashlib.sha256((P.parent / name).read_bytes()).hexdigest() == sha


@lru_cache(maxsize=10)
def weights(n):
    return np.random.default_rng(250712).multinomial(n, np.full(n, 1 / n), 20000)


def summarize(value, blocks, n):
    v = np.asarray(value, dtype=float)
    ok = np.isfinite(v)
    b = np.asarray(blocks, dtype=int)[ok]
    den = np.bincount(b, minlength=n)
    stat = dict(
        count=len(b),
        blocks=int((den > 0).sum()),
        valid=0,
        mean=np.nan,
        lo=np.nan,
        hi=np.nan,
    )
    if not len(b):
        return stat
    w = weights(n)
    size = w @ den
    num = w @ np.bincount(b, weights=v[ok], minlength=n)
    draws = num[size > 0] / size[size > 0]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    stat.update(mean=v[ok].mean(), lo=lo, hi=hi, valid=len(draws))
    return stat


def auc(y, v):
    return roc_auc_score(y, v) if len(np.unique(y)) == 2 else np.nan


def concordance(bad, risk, sign, same):
    values = []
    for group in [True, False] if same else [None]:
        use = sign == group if same else np.ones(4, bool)
        if not (use & bad).any() or not (use & ~bad).any():
            continue
        d = risk[use & bad][:, None] - risk[use & ~bad][None, :]
        values.append(((d > 0) + 0.5 * (d == 0)).mean())
    return np.mean(values) if values else np.nan


def witness(c, obs):
    """Can both mechanisms still produce exactly the two observed precisions?"""
    g, loc, _ = worlds(c)
    match = g.copy()
    for col in ("local", "signed"):
        match &= abs(c[col] @ MAPS.T - obs[col].to_numpy()[:, None]) < EPS
    for name, mask in [("world_loc", match & loc), ("world_other", match & ~loc)]:
        obs[name] = np.where(mask.any(1), mask.argmax(1), -1)
    return (obs.world_loc >= 0) & (obs.world_other >= 0)


def score_pools(q, x, bad, risk):
    c = coefficients(pool(x, q))
    e = pool(bad, q).reshape(-1, 8)
    for k, v in c.items():
        q[k] = (v * e).sum(1)
    q["direct"] = (top(pool(risk, q).reshape(-1, 8), 2) * e).sum(1) / 2
    q["gate"] = np.where(q.full_expected > 0, q.signed, q.local)
    q["quota_gain"] = q.quota - q.quota_local
    q["win"] = q.gain > EPS
    q["loss"] = q.gain < -EPS
    q["dominant"] = q.within > q.allocation + EPS
    q["joint"] = q.win & q.dominant
    q["strict_ambiguity"] = witness(c, q)
    q["world"] = e.astype(int) @ (2 ** np.arange(7, -1, -1))
    np.testing.assert_allclose(q.gain, q.allocation + q.within, atol=EPS)
    assert (~q.strict_ambiguity | q.ambiguous).all()
    assert (q.loc[~q.reallocated, "allocation"].abs() < EPS).all()
    return q


def discrimination(df, model, x, bad, risk, hidden, peer):
    sign = np.where(x > 0, 1, -1)
    evidence = {
        "full": risk["full"],
        "raw": -abs(x),
        "sign": risk["sign"],
        "hidden": -sign * hidden,
    }
    if model != "q15":
        evidence["peer"] = -sign * peer
    out = (
        df.iloc[::4][["source", "block", "task", "group"]].copy().reset_index(drop=True)
    )
    out["model"] = model
    out["errors"] = bad.sum(1)
    for label, same in [("all", False), ("same", True)]:
        for name, score in evidence.items():
            out[label + "_" + name] = [
                concordance(y, v, s > 0, same) for y, v, s in zip(bad, score, x)
            ]
    return out


def evaluate():
    verify_digest()
    df = pd.read_csv(P / "frame.csv")
    pd.testing.assert_frame_equal(df.drop(columns="gold"), pd.read_csv(P / "index.csv"))
    forecasts = pd.read_csv(P / "predictions.csv", float_precision="round_trip")
    forecasts_risk = pd.read_csv(P / "risks.csv", float_precision="round_trip")
    peer = scores("q15").full.to_numpy().reshape(-1, 4)
    results, summary, ranking, quality, audits, cal = [], [], [], [], [], []
    for model in MODELS:
        data = scores(model)
        x = data.full.to_numpy().reshape(-1, 4)
        bad = (x > 0) != df.gold.to_numpy().reshape(-1, 4)
        r = forecasts_risk[forecasts_risk.model == model]
        assert list(r.uid) == list(df.uid)
        risk = {k: r[k].to_numpy().reshape(-1, 4) for k in ["full", "sign", "absolute"]}
        rank = discrimination(
            df, model, x, bad, risk, data.hidden.to_numpy().reshape(-1, 4), peer
        )
        ranking.append(rank)
        obs = score_pools(
            forecasts[forecasts.model == model].copy(), x, bad, risk["full"]
        )
        results.append(obs)
        for source in df.source.unique():
            sel = df.source == source
            n = df.loc[sel, "block"].nunique()
            key = dict(model=model, source=source)
            q = obs[obs.source == source]
            u = rank[rank.source == source]
            for col in [
                "signed",
                "local",
                "gain",
                "allocation",
                "within",
                "matched",
                "quota",
                "quota_gain",
                "gate",
                "raw",
                "direct",
                "possible",
                "ambiguous",
                "reallocated",
                "loss",
                "win",
                "joint",
            ]:
                summary.append(dict(**key, metric=col, **summarize(q[col], q.block, n)))
            for col in ["local", "signed", "raw", "direct", "quota"]:
                summary.append(
                    dict(
                        **key,
                        metric="gate_minus_" + col,
                        **summarize(q.gate - q[col], q.block, n),
                    )
                )
            for label in ["all", "same"]:
                f = u[label + "_full"]
                for name in ["full", "raw", "hidden", "peer", "sign"]:
                    col = label + "_" + name
                    if col not in u:
                        continue
                    summary.append(
                        dict(**key, metric=col, **summarize(u[col], u.block, n))
                    )
                    if name != "full":
                        summary.append(
                            dict(
                                **key,
                                metric=label + "_minus_" + name,
                                **summarize(f - u[col], u.block, n),
                            )
                        )
            for subset, subset_rows in [
                ("ambiguous", q[q.win & q.ambiguous]),
                ("gains", q[q.win]),
            ]:
                h = subset_rows
                y = h.dominant.astype(float)
                for k in ["full", "uniform", "sign", "absolute"]:
                    v = h[k]
                    assert v.notna().all()
                    sq = (v - y) ** 2
                    stat = summarize(sq - (h.full - y) ** 2, h.block, n)
                    quality.append(
                        dict(
                            **key,
                            subset=subset,
                            method=k,
                            positives=int(y.sum()),
                            brier=sq.mean(),
                            auc=auc(y, v),
                            forecast=v.mean(),
                            observed=y.mean(),
                            **stat,
                        )
                    )
                    for b in range(5):
                        mask = np.minimum((v * 5).astype(int), 4) == b
                        cal.append(
                            dict(
                                **key,
                                subset=subset,
                                method=k,
                                bin=b,
                                n=int(mask.sum()),
                                forecast=v[mask].mean(),
                                observed=y[mask].mean(),
                            )
                        )
            for event in ["loss", "joint"]:
                for k in ["full", "sign", "absolute"]:
                    v = q[k + "_" + event]
                    y = q[event].astype(float)
                    quality.append(
                        dict(
                            **key,
                            subset=event,
                            method=k,
                            positives=int(y.sum()),
                            brier=((v - y) ** 2).mean(),
                            auc=auc(y, v),
                            forecast=v.mean(),
                            observed=y.mean(),
                            count=len(y),
                            blocks=q.block.nunique(),
                        )
                    )
            summary.append(
                dict(
                    **key,
                    metric="ambiguous_given_precisions",
                    **summarize(q.strict_ambiguity.where(q.win), q.block, n),
                )
            )
            wrong = bad.ravel()[sel]
            for k, v in {
                "full": risk["full"],
                "raw": -abs(x),
                "sign": risk["sign"],
                "absolute": risk["absolute"],
                "random": np.ones_like(x),
            }.items():
                w = top(v.ravel()[sel], len(wrong) // 4)
                hits = w @ wrong
                audits.append(
                    dict(
                        **key,
                        method=k,
                        total=len(w),
                        errors=wrong.sum(),
                        checks=w.sum(),
                        hits=hits,
                        precision=hits / w.sum(),
                        missed=wrong.sum() - hits,
                        residual=(wrong.sum() - hits) / (len(w) - w.sum()),
                    )
                )
    tables = {
        "pools": pd.concat(results),
        "summary": pd.DataFrame(summary),
        "ranking": pd.concat(ranking),
        "quality": pd.DataFrame(quality),
        "audit": pd.DataFrame(audits),
        "calibration": pd.DataFrame(cal),
    }
    for k, t in tables.items():
        save(t, k + ".csv")
    return tables


if __name__ == "__main__":
    evaluate()
