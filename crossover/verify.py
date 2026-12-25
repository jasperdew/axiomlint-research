"""Audit the archived run without loading any model or fetching any source."""

import argparse
import io
import json
import subprocess

import numpy as np
import pandas as pd

from crossover.analysis import checks, combined
from crossover.collect import short
from crossover.contracts import controlled
from crossover.models import MODELS, P
from followup.predicates import panel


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
    bank = pd.DataFrame(panel())
    bank["uid"] = bank.task + "-" + bank["item"].astype(str)
    for model in MODELS:
        checks(bank, pd.read_csv(P / f"bank_{model}.csv"))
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


def compare():
    """Compare regenerated results with the checked-out Git revision."""
    names = (
        "planning",
        "effects",
        "units",
        "matches",
        "omissions",
        "policies",
        "regroup",
        "draws",
        "contrasts",
        "diagnostics",
        "shared",
    )
    for name in names:
        ref = subprocess.check_output(
            ["git", "show", f"HEAD:crossover/{name}.csv"], cwd=P
        )
        pd.testing.assert_frame_equal(
            pd.read_csv(P / f"{name}.csv"),
            pd.read_csv(io.BytesIO(ref)),
            check_dtype=False,
            check_exact=False,
            atol=1e-8,
            rtol=1e-8,
            obj=name,
        )
    print(f"Matched {len(names)} derived CSVs against HEAD.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help=compare.__doc__)
    args = parser.parse_args()
    verify()
    if args.compare:
        compare()
