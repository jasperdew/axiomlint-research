"""Planning sensitivity only. Resample whole projects or nest resampled functions."""

import numpy as np
import pandas as pd
from followup.analysis import data, weights, features, error, P


def simulate(dev, seed=1337):
    rng = np.random.default_rng(seed)
    library = []
    for _, x in dev.groupby("project"):
        if len(x) < 4:
            continue
        x = x.reset_index(drop=True)
        a = features(x[["base", "task"]])
        y = error(x).to_numpy()
        groups = list(x.groupby("task").indices.values())

        def gain(idx):
            k = len(idx) // 4
            if not k:
                return np.nan
            w = weights(a.signed.to_numpy()[idx], k) - weights(
                a.local.to_numpy()[idx], k
            )
            return w @ y[idx] / k

        draws = [
            gain(
                np.concatenate(
                    [groups[j] for j in rng.integers(len(groups), size=len(groups))]
                )
            )
            for _ in range(500)
        ]
        library.append((gain(np.arange(len(x))), np.array(draws)))
    out = []
    for mode in ("project", "nested"):
        pop = np.array([[g] * 500 if mode == "project" else d for g, d in library])
        # conditional on an eligible draw for the same project
        for row in pop:
            row[np.isnan(row)] = rng.choice(row[np.isfinite(row)], np.isnan(row).sum())
        for n in (10, 20, 30, 50, 80, 120, 200, 400, 800):
            draws = rng.choice(pop.ravel(), (5000, n)) - pop.mean() + 0.05
            avg = draws.mean(1)
            lower = avg - 1.96 * draws.std(axis=1, ddof=1) / np.sqrt(n)
            out.append(
                dict(
                    mode=mode,
                    projects=n,
                    dev_sd=pop.std(),
                    positive_lower=(lower > 0).mean(),
                    both=((lower > 0) & (avg >= 0.05)).mean(),
                )
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    a = simulate(data("dev", "llama"))
    print(a)
    a.to_csv(P / "power.csv", index=False, float_format="%.8f")
