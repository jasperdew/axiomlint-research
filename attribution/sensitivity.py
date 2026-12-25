"""Exploratory diagnostics motivated by pooled AUROC and Gemma's constant sign."""

import numpy as np
import pandas as pd

from attribution.evaluate import auc, summarize
from attribution.forecast import save, scores
from attribution.panel import MODELS
from attribution.verify import read
from crossover.design import top


def main():
    q = read("pools")
    frame = read("frame")
    rows = []
    for model in MODELS:
        data = scores(model)
        for source in ["program", "schema"]:
            use = frame.source == source
            x = data.full.to_numpy()[use]
            wrong = (x > 0) != frame.gold.to_numpy()[use]
            n = len(x) // 4
            reviews = top(-abs(x), n)
            rates = wrong.reshape(-1, 4).mean(1)
            totals = reviews.reshape(-1, 4).sum(1)
            hit = (reviews * wrong).reshape(-1, 4).sum(1)
            expected = totals * rates
            excess = hit - expected
            b = frame.block.to_numpy()[use][::4]
            stat = summarize(excess, b, len(np.unique(b)))
            d = q[(q.model == model) & (q.source == source)]
            change = d[d.possible]
            rows.append(
                dict(
                    model=model,
                    source=source,
                    checks=n,
                    hits=hit.sum(),
                    shuffled_hits=expected.sum(),
                    random_hits=wrong.mean() * n,
                    raw_precision=hit.mean(),
                    random_precision=wrong.mean(),
                    allocation=expected.mean() - wrong.mean(),
                    within=excess.mean(),
                    lo=stat["lo"],
                    hi=stat["hi"],
                    changed=len(change),
                    pools=len(d),
                    loss_all=auc(d.loss, d.full_loss),
                    loss_change_flag=auc(d.loss, d.possible.astype(int)),
                    loss_on_changes=auc(change.loss, change.full_loss),
                    joint_all=auc(d.joint, d.full_joint),
                    joint_on_changes=auc(change.joint, change.full_joint),
                )
            )
    save(pd.DataFrame(rows), "sensitivity.csv")


if __name__ == "__main__":
    main()
