"""Normal approximation from paired pilot contract outcomes."""

from math import ceil
from statistics import NormalDist

import numpy as np
import pandas as pd

from delegation.tasks import AUTHORS, P


def main():
    df = pd.read_csv(P / "contracts.csv")
    out = []
    normal = NormalDist()
    for model in AUTHORS:
        g = df[(df.model == model) & (df.arm == "tool")].pivot(
            index="task", columns="policy", values="accuracy"
        )
        for control in ["random", "long", "short", "first"]:
            delta = g.margin - g[control]
            sd = delta.std()
            n = ceil(((normal.inv_cdf(0.975) + normal.inv_cdf(0.80)) * sd / 0.01) ** 2)
            out.append(
                dict(
                    model=model,
                    control=control,
                    sd=sd,
                    edge=delta.mean(),
                    n80=n,
                    mde480=(normal.inv_cdf(0.975) + normal.inv_cdf(0.80))
                    * sd
                    / np.sqrt(480),
                )
            )
    stats = pd.DataFrame(out)
    print(stats.round(4).to_string(index=False))
    stats.to_csv(P / "transfer/power.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
