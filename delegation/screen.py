"""Development headroom under exact verification, one check per four calls."""

from pathlib import Path

import numpy as np
import pandas as pd

from attribution.panel import MODELS
from crossover.design import top

P = Path(__file__).parent
ROOT = P.parent
CHOICES = ["margin", "random", "long", "short", "first"]


def load(model, source):
    if source == "controlled":
        frame = pd.read_csv(ROOT / "crossover/frame.csv").iloc[:768]
        data = pd.read_csv(ROOT / "crossover" / f"test_{model}.csv").iloc[:768]
        return frame, data.score, data.tokens, data.uid, "cluster"
    frame = pd.read_csv(ROOT / "attribution/frame.csv")
    frame = frame[frame.source == source].reset_index(drop=True)
    data = pd.read_csv(
        ROOT
        / "attribution"
        / (("" if source == "program" else "schema_") + model + ".csv")
    )
    return frame, data.full, data.full_tokens, data.uid, "block"


def summarize(model, source):
    f, x, t, uid, unit = load(model, source)
    assert f.uid.equals(uid) and f.uid.is_unique
    assert (f.task.to_numpy().reshape(-1, 4) == f.task.to_numpy()[::4, None]).all()
    err = ((x > 0) != f.gold).to_numpy().reshape(-1, 4)
    t = t.to_numpy().reshape(-1, 4)
    policy = [
        -abs(x.to_numpy().reshape(-1, 4)),
        np.ones_like(t),
        t,
        -t,
        np.broadcast_to([1, 0, 0, 0], t.shape),
    ]
    hit = np.stack([(top(a, 1) * err).sum(1) for a in policy], axis=1)
    y = pd.DataFrame(hit / 4, columns=CHOICES)
    g = y.groupby(f[unit].to_numpy()[::4])
    n = g.ngroups
    w = np.random.default_rng(
        81035 + ["controlled", "program", "schema"].index(source)
    ).multinomial(n, np.full(n, 1 / n), 20000)
    boot = (w @ g.sum().to_numpy()) / (w @ g.size().to_numpy())[:, None]
    return (len(t), 1 - err.mean(), y.mean().to_numpy(), boot)


def main():
    rows = []
    for model in MODELS:
        panels = ["controlled", "program", "schema"]
        stats = [summarize(model, s) for s in panels]
        stats.append(
            (
                sum(x[0] for x in stats),
                *[np.mean([x[i] for x in stats], axis=0) for i in [1, 2, 3]],
            )
        )
        for source, (n, base, v, boot) in zip(panels + ["equal"], stats):
            d = boot[:, 0] - boot[:, 1]
            lo, hi = np.quantile(d, [0.025, 0.975])
            rows.append(
                dict(
                    model=model,
                    source=source,
                    suites=n,
                    direct=base,
                    **dict(zip(CHOICES, base + v)),
                    vs_random=v[0] - v[1],
                    lo=lo,
                    hi=hi,
                    vs_best=v[0] - v[1:].max(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(P / "screen.csv", index=False, float_format="%.12g")
    print(df.round(4).to_string(index=False))
    passed = [
        r.model
        for r in df[df.source == "equal"].itertuples()
        if r.vs_random >= 0.01
        and r.vs_best > 0
        and ((df.model == r.model) & (df.source != "equal") & (df.vs_random > 0)).sum()
        >= 2
    ]
    print("Passing authors", passed)


if __name__ == "__main__":
    main()
