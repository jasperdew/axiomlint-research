"""Check frozen inputs, forecast alignment, replay, and independent identities."""

import argparse
import io
import json
import subprocess

import numpy as np
import pandas as pd

from attribution.evaluate import verify_digest
from attribution.forecast import MAPS, grouping, scores
from attribution.panel import MODELS, P, compact, digest, programs

DERIVED = (
    "planning risks predictions pools summary ranking quality audit calibration "
    "checks cost witnesses stress sensitivity polarity_items polarity_summary"
).split()


def read(name):
    return pd.read_csv(P / f"{name}.csv", float_precision="round_trip")


def verify():
    verify_digest()
    frame = read("frame")
    pd.testing.assert_frame_equal(frame.drop(columns="gold"), read("index"))
    assert frame.uid.is_unique and frame.gold.isin([0, 1]).all()
    assert frame.groupby(["source", "task"]).size().eq(4).all()
    assert frame.groupby(["source", "task"]).block.nunique().eq(1).all()
    assert frame[frame.source == "schema"].groupby("group").block.nunique().eq(1).all()
    assert frame.groupby("source").size().to_dict() == dict(program=1536, schema=392)
    for generated, row in zip(
        programs(), frame[frame.source == "program"].itertuples(), strict=True
    ):
        source, block, task, group, spec, call, y = generated
        assert (source, block, task, group, y) == (
            row.source,
            row.block,
            row.task,
            row.group,
            row.gold,
        )
        assert row.uid == digest(compact([spec, call]))
    predictions = read("predictions")
    pairs = grouping(frame)
    obs = read("pools")
    pd.testing.assert_frame_equal(obs[predictions.columns], predictions)
    checks = read("checks")
    witnesses = read("witnesses")
    assert len(checks) == len(witnesses) == obs.win.sum()
    assert (checks.total <= 8).all() and (checks.oracle <= checks.adaptive).all()
    assert np.allclose(checks.total, checks.initial + checks.adaptive)
    assert np.allclose(checks.initial + checks.exhaustive, 8)
    repeats = 0
    for model in MODELS:
        data = scores(model)
        assert frame.uid.equals(data.uid)
        assert np.isfinite(data[["full", "hidden"]]).all().all()
        for prefix, source in [("", "program"), ("schema_", "schema")]:
            meta = json.loads((P / f"{prefix}{model}.json").read_text())
            for mode in ["full", "hidden"]:
                r = meta[mode]
                assert r["rows"] == (frame.source == source).sum()
                assert 0 < r["unique"] <= r["rows"]
                assert r["threads"] == 9 and len(set(r["choices"])) == 2
                repeats += r["repeat_flips"]
        q = obs[obs.model == model].reset_index(drop=True)
        pd.testing.assert_frame_equal(pairs, q[pairs.columns])
        x = data.full.to_numpy().reshape(-1, 4)
        e = (x > 0) != frame.gold.to_numpy().reshape(-1, 4)
        bad = np.hstack([e[q.i], e[q.j]])
        np.testing.assert_array_equal(MAPS[q.world], bad)
        # Reconstruct the two priorities and top-two tie weights independently.
        local = abs(x).mean(1, keepdims=True) - abs(x)
        signed = np.where(x > 0, 1, -1) * (x.mean(1, keepdims=True) - x)
        weights = []
        for key, z in [("local", local), ("signed", signed)]:
            p = np.hstack([z[q.i], z[q.j]])
            cut = np.sort(p, axis=1)[:, -2, None]
            w = (
                (p > cut)
                + (
                    (p == cut)
                    * (2 - (p > cut).sum(1, keepdims=True))
                    / (p == cut).sum(1, keepdims=True)
                )
            ) / 2
            weights.append(w)
            np.testing.assert_allclose((w * bad).sum(1), q[key], atol=1e-10)
        d = weights[1] - weights[0]
        a = d[:, :4].sum(1) * (bad[:, :4].mean(1) - bad[:, 4:].mean(1))
        np.testing.assert_allclose(q.allocation, a, atol=1e-10)
        np.testing.assert_allclose(q.within, q.signed - q.local - a, atol=1e-10)
        assert q.loc[q.win, "full"].between(0, 1).all()
        h = witnesses[witnesses.model == model].reset_index(drop=True)
        assert np.array_equal(h[["i", "j", "world"]], q.loc[q.win, ["i", "j", "world"]])
        # Audit each recorded stop by enumerating every compatible error map.
        runs = checks[checks.model == model]
        assert np.array_equal(runs[["i", "j"]], q.loc[q.win, ["i", "j"]])
        for k, r in zip(np.flatnonzero(q.win), runs.itertuples(), strict=True):
            revealed = sum(weights)[k] > 0
            assert revealed.sum() == r.initial
            possible = (MAPS[:, revealed] == bad[k, revealed]).all(1)
            alloc = d[k, :4].sum() * (MAPS[:, :4].mean(1) - MAPS[:, 4:].mean(1))
            decision = MAPS @ d[k] - 2 * alloc > 1e-9
            path = [] if pd.isna(r.path) else [int(i) for i in str(r.path).split("-")]
            assert len(path) == r.adaptive
            for i in path:
                assert not revealed[i] and len(np.unique(decision[possible])) == 2
                revealed[i] = True
                possible &= MAPS[:, i] == bad[k, i]
            assert possible.any() and (decision[possible] == q.dominant.iloc[k]).all()
        mask = np.zeros(len(q), bool)
        mask[q.win] = h.strict
        use = sum(weights)[mask] > 0
        sign = np.hstack([x[q.i], x[q.j]])[mask] > 0
        for col, sgn in [("loc_map", 1), ("alloc_map", -1)]:
            v = MAPS[h.loc[h.strict, col]]
            assert np.array_equal(v[use], bad[mask][use])
            for category in (sign, ~sign):
                assert np.array_equal(
                    (v * category).sum(1), (bad[mask] * category).sum(1)
                )
            alloc = d[mask, :4].sum(1) * (v[:, :4].mean(1) - v[:, 4:].mean(1))
            assert ((q.gain.to_numpy()[mask] - 2 * alloc) * sgn > 1e-9).all()
    from attribution.polarity import panel

    extension = read("polarity_items")
    calls = panel()
    assert [digest(compact([r[4], r[5]])) for r in calls] == extension.uid.tolist()
    assert [r[-1] for r in calls] == extension.truth.tolist()
    for mapping in ("normal", "inverse"):
        raw = read(mapping)
        assert raw.uid.equals(extension.uid)
        for condition in ("first", "last"):
            np.testing.assert_array_equal(
                raw[condition], extension[mapping + "_" + condition]
            )
    delta = (
        extension.normal_first
        + extension.normal_last
        - extension.inverse_first
        - extension.inverse_last
    ) / 2
    np.testing.assert_allclose(delta, extension.contrast, atol=1e-12)
    print(
        f"Verified {len(frame)} cases, {len(obs)} pools, {len(checks)} audits, {repeats} repeat flips."
    )


def compare():
    for key in DERIVED:
        ref = subprocess.check_output(
            ["git", "show", f"HEAD:attribution/{key}.csv"], cwd=P
        )
        pd.testing.assert_frame_equal(
            read(key),
            pd.read_csv(io.BytesIO(ref), float_precision="round_trip"),
            check_dtype=False,
            check_exact=False,
            atol=1e-8,
            rtol=1e-8,
            obj=key,
        )
    print(f"Reproduced {len(DERIVED)} files at HEAD.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    verify()
    if args.compare:
        compare()
