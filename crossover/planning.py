"""Planning proxy using only previously inspected fixed-panel outputs."""

from statistics import NormalDist

import numpy as np
import pandas as pd

from crossover.design import tasks, match
from crossover.models import P


def main():
    out = []
    for model in ["llama", "gemma"]:
        d = pd.read_csv(P.parent / "followup" / f"fixed_{model}.csv")
        x = d.base.to_numpy().reshape(-1, 4)
        y = d.gold.to_numpy().reshape(-1, 4)
        family = d.project.to_numpy()[::4]
        values = []
        for parity in [0, 1]:
            test = family % 2 == parity
            v, ok = tasks(x[test], x[~test], y[test])
            n = len(match(x[~test])[0])
            g = family[test][ok]
            values.extend(v[ok][g == key].mean() for key in np.unique(g))
            print(model, parity, n, len(np.unique(g)))
        sd = np.std(values, ddof=1)
        for blocks in [24, 36, 48]:
            power = NormalDist().cdf(0.05 * np.sqrt(blocks) / sd - 1.96)
            out.append(
                dict(
                    model=model,
                    pilot_families=len(values),
                    sd=sd,
                    blocks=blocks,
                    power=power,
                )
            )
    df = pd.DataFrame(out)
    print(df)
    df.to_csv(P / "planning.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
