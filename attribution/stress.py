"""Preserve checked items and the entire confusion matrix, exclude ties."""

import numpy as np
import pandas as pd

from attribution.evaluate import summarize, verify_digest
from attribution.forecast import EPS, MAPS, coefficients, pool, save, scores
from attribution.panel import MODELS, P


def alternatives(x, c, e):
    used = (c["signed"] + c["local"]) > 0
    consistent = np.ones((len(e), 256), dtype=bool)
    for i in range(8):
        consistent &= ~used[:, i, None] | (e[:, i, None] == MAPS[:, i])
    sign = x.reshape(-1, 8) > 0
    for part in (sign, ~sign):
        consistent &= (part @ MAPS.T) == (part * e).sum(1)[:, None]
    target = (c["within"] - c["allocation"]) @ MAPS.T
    good = consistent & (target > EPS)
    other = consistent & (target < -EPS)
    return dict(
        compatible=consistent.sum(1),
        strict=good.any(1) & other.any(1),
        loc_map=np.where(good.any(1), good.argmax(1), -1),
        alloc_map=np.where(other.any(1), other.argmax(1), -1),
    )


def main():
    verify_digest()
    obs = pd.read_csv(P / "pools.csv")
    idx = pd.read_csv(P / "index.csv")
    out = []
    summary = []
    for model in MODELS:
        q = obs[(obs.model == model) & obs.win].copy()
        if q.empty:
            continue
        x = pool(scores(model).full.to_numpy().reshape(-1, 4), q)
        result = alternatives(x, coefficients(x), MAPS[q.world])
        assert (result["compatible"] >= 1).all()
        assert (~result["strict"] | q.strict_ambiguity).all()
        h = q[["model", "source", "block", "i", "j", "world"]].assign(**result)
        out.append(h)
        for source, t in h.groupby("source"):
            n = idx.loc[idx.source == source, "block"].nunique()
            summary.append(
                dict(
                    model=model,
                    source=source,
                    examples=int(t.strict.sum()),
                    **summarize(t.strict, t.block, n),
                )
            )
    save(pd.concat(out), "witnesses.csv")
    save(pd.DataFrame(summary), "stress.csv")


if __name__ == "__main__":
    main()
