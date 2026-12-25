"""Scalar independent replay. Use recorded choices, never the main policy formulas."""

import argparse
import io
import json
import math
import subprocess

import pandas as pd

from delegation.tasks import AUTHORS, P, generate, reference


def records(name):
    return pd.read_csv(P / (name + ".csv"), float_precision="round_trip").to_dict(
        "records"
    )


def alternatives(group, policy):
    if policy == "none":
        return [()]
    if policy == "always":
        return [tuple(range(4))]
    if policy == "requested":
        return [tuple(i for i, r in enumerate(group) if r["request"] > 0)]
    if policy == "random":
        return [(0,), (1,), (2,), (3,)]
    if policy == "first":
        return [(0,)]
    scores = {
        "short": [-r["direct_tokens"] for r in group],
        "long": [r["direct_tokens"] for r in group],
        "explicit": [r["request"] for r in group],
        "margin": [-abs(r["direct"]) for r in group],
    }[policy]
    return [(i,) for i, y in enumerate(scores) if y == max(scores)]


def replay(model):
    frame = list(generate())
    prompts = records(model)
    bindings = records(model + "_binding")
    meta = json.loads((P / (model + ".json")).read_text())
    assert len(frame) == len(prompts) == 512 and len(bindings) == 128
    assert len({r["call"] for r in frame}) == 512
    assert (meta["model"], meta["threads"]) == (model, 9)
    for name in ["binding", "direct", "request", "review"]:
        rows = bindings if name == "binding" else prompts
        assert meta[name]["inputs"] == len(rows)
        assert meta[name]["tokens"] == sum(r[name + "_tokens"] for r in rows)
    results = [r for r in records("policies") if r["model"] == model]
    assert len(results) == 20
    saved = [r for r in records("items") if r["model"] == model]
    assert len(saved) == 512
    for p in results:
        correct = broken = fixed = ncalls = extra = tokens = 0
        arm = p["arm"]
        policy = p["policy"]
        for k, b in enumerate(bindings):
            group = prompts[4 * k : 4 * k + 4]
            tests = frame[4 * k : 4 * k + 4]
            rollouts = alternatives(group, policy)
            assert all(t["task"] == b["task"] for t in tests)
            chosen = tests[0]["options"][max(range(4), key=lambda j: b["ABCD"[j]])]
            for selected in rollouts:
                prob = 1 / len(rollouts)
                if arm in ("tool", "ideal"):
                    ncalls += prob * len(selected)
                if arm == "tool" and selected:
                    extra += prob
                    tokens += prob * b["binding_tokens"]
                for i, (prompt, test) in enumerate(zip(group, tests)):
                    actual = saved[4 * k + i]
                    assert prompt["uid"] == actual["uid"] == test["uid"]
                    if policy in ("explicit", "requested"):
                        extra += prob
                        tokens += prob * prompt["request_tokens"]
                    gold = reference(test["stat"], test["op"], test["x"], test["t"])
                    tool = reference(test["stat"], chosen, test["x"], test["t"])
                    assert (
                        actual["tool"] == tool
                        and actual["gold"] == gold == actual["ideal"]
                    )
                    direct = prompt["direct"] > 0
                    after = direct
                    if i in selected:
                        if arm == "review":
                            extra += prob
                            tokens += prob * prompt["review_tokens"]
                            after = prompt["review"] > 0
                        elif arm == "ideal":
                            after = gold
                        elif arm == "tool":
                            after = tool
                    correct += prob * (after == gold)
                    fixed += prob * (direct != gold and after == gold)
                    broken += prob * (direct == gold and after != gold)
        for tag, v in dict(
            accuracy=correct / 512,
            fixed=fixed,
            broken=broken,
            calls=ncalls,
            extra_prompts=extra,
            extra_tokens=tokens,
        ).items():
            assert math.isclose(p[tag], v, abs_tol=1e-8, rel_tol=1e-9), (
                model,
                arm,
                policy,
                tag,
                p[tag],
                v,
            )
    val = {(r["arm"], r["policy"]): r["accuracy"] for r in results}
    selected = val["tool", "margin"]
    passed = selected - val["tool", "random"] >= 0.01 and selected > max(
        val["direct", "none"], *(val["tool", k] for k in ("short", "long", "first"))
    )
    assert passed == next(
        r["passed"] for r in records("decision") if r["model"] == model
    )
    print(model, "20 policies verified", "pass" if passed else "stop")


def compare():
    for name in [
        "screen",
        "policies",
        "items",
        "contracts",
        "contrasts",
        "decision",
        "diagnostics",
    ]:
        path = P / (name + ".csv")
        ref = subprocess.check_output(
            ["git", "show", f"HEAD:delegation/{name}.csv"], cwd=P
        )
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            pd.read_csv(io.BytesIO(ref)),
            check_dtype=False,
            check_exact=False,
            atol=1e-8,
            rtol=1e-8,
            obj=name,
        )
    print("Seven derived datasets matched HEAD.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    for model in AUTHORS:
        replay(model)
    if args.compare:
        compare()
