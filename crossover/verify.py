"""Audit the archived run without loading any model or fetching any source."""

import json

import numpy as np
import pandas as pd

from crossover.analysis import checks, combined
from crossover.collect import short
from crossover.contracts import controlled
from crossover.models import MODELS, P


def verify():
    frame = combined("frame.csv", "exercism.csv")
    assert frame.uid.is_unique
    assert (frame.groupby(["source", "task"]).size() == 4).all()
    assert frame.gold.isin([0, 1]).all()
    assert frame.groupby("source").size().to_dict() == dict(
        controlled=768, algorithms=240, exercism=20, pypi=32
    )
    for r, s in zip(
        controlled(), frame[frame.source == "controlled"].itertuples(), strict=True
    ):
        assert short(f"{r['source']}|{r['task']}|{r['spec']}|{r['call']}") == s.uid
        assert r["gold"] == s.gold
    for model in MODELS:
        scores = combined(f"test_{model}.csv", f"supplement_{model}.csv")
        checks(frame, scores)
        for group in ["bank", "test", "supplement"]:
            meta = json.loads((P / f"{group}_{model}.json").read_text())
            x = pd.read_csv(P / f"{group}_{model}.csv")
            assert meta["rows"] == len(x) and meta["tokens"] == x.tokens.sum()
            assert meta["ties"] == (x.score == 0).sum()
    a = pd.read_csv(P / "policies.csv")
    np.testing.assert_allclose(a.delta, a.allocation + a.ranking, atol=1e-8)
    np.testing.assert_allclose(a.delta, a.signed - a.local, atol=1e-8)
    np.testing.assert_allclose(a.quota_delta, a.quota_signed - a.quota_local, atol=1e-8)
    b = pd.read_csv(P / "effects.csv")
    assert b.loc[b.pairs > 0, "fixed_shift"].eq(0).all()
    assert b.loc[b.pairs == 0, "error_shift"].isna().all()
    assert b.loc[b.pairs > 0, "forced"].min() >= -1e-10
    c = pd.read_csv(P / "draws.csv")
    assert (c.groupby("model").size() == 2000).all()
    assert c.groupby("model").quota_delta.std().max() < 1e-9
    for r in a[a.source == "controlled"].itertuples():
        np.testing.assert_allclose(
            c[c.model == r.model].quota_delta, r.quota_delta, atol=1e-9
        )
    print(
        f"Verified {len(frame)} cases, {len(MODELS)} checkpoints, {len(c)} regrouping results."
    )


if __name__ == "__main__":
    verify()
