"""Fit on archived scores only and issue forecasts without access to new labels."""

import hashlib
from itertools import combinations, product

import numpy as np
import pandas as pd

from attribution.panel import MODELS, P
from crossover.analysis import features
from crossover.design import priority, top
from followup.analysis import fit

MAPS = np.array(list(product([0.0, 1.0], repeat=8)))
EPS = 1e-9
COLS = {"full": [0, 1, 2, 3, 4, 5], "sign": [3, 4], "absolute": [0, 1, 5]}
OLD = P.parent / "crossover"


def train(model):
    frame = pd.read_csv(OLD / "frame.csv").iloc[:768]
    assert set(frame.source) == {"controlled"}
    data = pd.read_csv(OLD / f"test_{model}.csv").iloc[:768]
    assert frame.uid.equals(data.uid)
    x = data.score.to_numpy().reshape(-1, 4)
    bad = (x.ravel() > 0) != frame.gold.to_numpy()
    models = {k: fit(features(x)[:, c], bad) for k, c in COLS.items()}
    return models, x, bad


def predict(models, x):
    return {
        k: np.clip(
            f.predict_proba(features(x)[:, COLS[k]])[:, 1], 0.001, 0.999
        ).reshape(-1, 4)
        for k, f in models.items()
    }


def coefficients(x):
    """Weights are divided by the total review budget of two."""

    def pooled(rule):
        return top(priority(x, rule).reshape(-1, 8), 2) / 2

    def quota(rule):
        return top(priority(x, rule), 1).reshape(-1, 8) / 2

    s, l = pooled("signed"), pooled("local")
    d = s - l
    a = np.repeat(d.reshape(-1, 2, 4).mean(2), 4, axis=1)
    q = quota("signed")
    uniform_s = np.repeat(s.reshape(-1, 2, 4).mean(2), 4, axis=1)
    return dict(
        signed=s,
        local=l,
        raw=pooled("raw"),
        quota=q,
        quota_local=quota("local"),
        gain=d,
        allocation=a,
        within=d - a,
        matched=s - uniform_s,
    )


def worlds(c):
    gains = c["gain"] @ MAPS.T
    excess = c["within"] @ MAPS.T
    return gains > EPS, excess > (gains - excess) + EPS, gains < -EPS


def integrate(p, gain, loc, loss):
    logmass = np.log(p) @ MAPS.T + np.log1p(-p) @ (1 - MAPS).T
    mass = np.exp(logmass)
    np.testing.assert_allclose(mass.sum(1), 1, atol=1e-12)
    total = (mass * gain).sum(1)
    joint = (mass * gain * loc).sum(1)
    return (
        np.divide(joint, total, out=np.full(len(p), np.nan), where=total > 0),
        joint,
        (mass * loss).sum(1),
    )


def grouping(index):
    meta = index.iloc[::4].reset_index(drop=True)
    assert np.array_equal(index.task.to_numpy(), np.repeat(meta.task.to_numpy(), 4))
    pairs = []
    for _, g in meta.groupby(["source", "block"], sort=False):
        pairs.extend(combinations(g.index, 2))
    i, j = np.array(pairs).T
    out = meta.iloc[i][["source", "block"]].reset_index(drop=True)
    out["i"], out["j"] = i, j
    return out


def pool(x, pairs):
    return np.stack([x[pairs.i], x[pairs.j]], axis=1)


def forecast(x, risk, pairs):
    c = coefficients(pool(x, pairs))
    gain, loc, loss = worlds(c)
    out = pairs.copy()
    out["possible"] = gain.any(1)
    out["ambiguous"] = (gain & loc).any(1) & (gain & ~loc).any(1)
    out["reallocated"] = np.any(abs(c["allocation"]) > EPS, axis=1)
    out["uniform"] = np.divide(
        (gain & loc).sum(1),
        gain.sum(1),
        out=np.full(len(out), np.nan),
        where=gain.any(1),
    )
    for k, v in risk.items():
        p = pool(v, pairs).reshape(-1, 8)
        out[k], out[k + "_joint"], out[k + "_loss"] = integrate(p, gain, loc, loss)
        out[k + "_expected"] = (p * c["gain"]).sum(1)
    return out


def development():
    rows = []
    for model in MODELS:
        _, x, bad = train(model)
        pairs = grouping(
            pd.DataFrame(
                dict(task=np.arange(768) // 4, source="dev", block=np.arange(768) // 32)
            )
        )
        c = coefficients(pool(x, pairs))
        gain, loc, _ = worlds(c)
        amb = (gain & loc).any(1) & (gain & ~loc).any(1)
        e = pool(bad.reshape(-1, 4), pairs).reshape(-1, 8)
        win = (c["gain"] * e).sum(1) > EPS
        dom = ((c["within"] - c["allocation"]) * e).sum(1) > EPS
        rows.append(
            dict(
                model=model,
                pools=len(e),
                changed=int(gain.any(1).sum()),
                gains=int(win.sum()),
                eligible=int((win & amb).sum()),
                dominant=int((win & amb & dom).sum()),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(P / "planning.csv", index=False)
    print(df.to_string(index=False))


def scores(key):
    return pd.concat(
        [
            pd.read_csv(P / f"{prefix}{key}.csv", float_precision="round_trip")
            for prefix in ("", "schema_")
        ],
        ignore_index=True,
    )


def save(df, name):
    df.to_csv(P / name, index=False, float_format="%.17g")


def main():
    idx = pd.read_csv(P / "index.csv")
    assert "gold" not in idx and idx.uid.is_unique
    pairs = grouping(idx)
    base = []
    results = []
    for model in MODELS:
        data = scores(model)
        assert idx.uid.equals(data.uid)
        x = data.full.to_numpy().reshape(-1, 4)
        risk = predict(train(model)[0], x)
        base.append(
            pd.DataFrame({k: v.ravel() for k, v in risk.items()}).assign(
                model=model, uid=idx.uid
            )
        )
        results.append(forecast(x, risk, pairs).assign(model=model))
    save(pd.concat(base), "risks.csv")
    save(pd.concat(results), "predictions.csv")
    paths = ["index.csv", "risks.csv", "predictions.csv"] + [
        prefix + k + ".csv" for k in MODELS for prefix in ("", "schema_")
    ]
    lines = [
        hashlib.sha256((P / f).read_bytes()).hexdigest() + "  attribution/" + f
        for f in paths
    ]
    (P / "predictions.sha256").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--development"]:
        development()
    else:
        main()
