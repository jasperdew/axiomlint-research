"""Evaluate recorded routes against independently executed potential outcomes."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from crossover.design import top
from delegation.tasks import AUTHORS, P, generate, reference, run_tool


def read(name):
    return pd.read_csv(P / (name + ".csv"), float_precision="round_trip")


def route(x, t, request):
    # No specification, reference labels or tool output available to this function.
    first = np.broadcast_to([1.0, 0.0, 0.0, 0.0], x.shape)
    return dict(
        margin=top(-abs(x), 1),
        random=np.full_like(x, 0.25, dtype=float),
        first=first,
        long=top(t, 1),
        short=top(-t, 1),
        explicit=top(request, 1),
        requested=(request > 0).astype(float),
        always=np.ones_like(first),
    )


def prepare(model):
    rows = list(generate())
    assert rows == json.loads((P / "tasks.json").read_text())
    data = read(model)
    bindings = read(model + "_binding")
    assert [r["uid"] for r in rows] == list(data.uid)
    assert [r["task"] for r in rows[::4]] == list(bindings.task)
    assert np.isfinite(data.iloc[:, 1:].to_numpy()).all()
    assert np.isfinite(bindings.iloc[:, 1:].to_numpy()).all()
    assert (bindings.choice == bindings[list("ABCD")].to_numpy().argmax(axis=1)).all()
    w = route(
        *[
            data[k].to_numpy().reshape(-1, 4)
            for k in ("direct", "direct_tokens", "request")
        ]
    )
    for k in w:
        if k not in ("always", "requested"):
            np.testing.assert_allclose(w[k].sum(1), 1)
    f = data.copy()
    for name, value in w.items():
        f["weight_" + name] = value.ravel()
    f["chosen_op"] = np.repeat(
        [r["options"][int(c)] for r, c in zip(rows[::4], bindings.choice)], 4
    )
    for k in ["task", "stat", "op", "item"]:
        f[k] = [r[k] for r in rows]
    f["binding_tokens"] = np.repeat(bindings.binding_tokens.to_numpy(), 4)
    return f


def outcomes(f):
    rows = list(generate())
    result = f.copy()
    # Execute the intended binding and the model binding with the same Python backend.
    result["tool"] = [
        int(run_tool(r["stat"], int(op), r["x"], r["t"]))
        for r, op in zip(rows, f.chosen_op, strict=True)
    ]
    result["ideal"] = [int(run_tool(r["stat"], r["op"], r["x"], r["t"])) for r in rows]
    result["gold"] = [int(reference(r["stat"], r["op"], r["x"], r["t"])) for r in rows]
    assert result.gold.equals(result.ideal)
    return result


@lru_cache(maxsize=1)
def resampling():
    rng = np.random.default_rng(17191)
    return (
        np.hstack(
            [rng.multinomial(16, np.full(16, 1 / 16), 20000) for _ in range(8)]
        ).astype(float)
        / 128
    )


def paired(values):
    v = np.asarray(values).reshape(8, 16)
    lo, hi = np.quantile(resampling() @ v.ravel(), [0.025, 0.975])
    leave = (v.sum() - v.sum(1)) / 112
    return dict(mean=v.mean(), lo=lo, hi=hi, omit_min=leave.min(), omit_max=leave.max())


def panel(f, model):
    assert np.array_equal(f.stat, np.repeat(np.arange(8), 64))

    def matrix(k):
        return f[k].to_numpy().reshape(-1, 4)

    gold = matrix("gold")
    err = (matrix("direct") > 0) != gold
    base = (~err).mean(1)
    rows = []
    values = {}
    cases = []
    for arm in ["direct", "tool", "ideal", "review"]:
        if arm == "direct":
            names = ["none"]
        elif arm == "review":
            names = ["margin", "always", "random"]
        else:
            names = [
                "margin",
                "random",
                "first",
                "long",
                "short",
                "explicit",
                "requested",
                "always",
            ]
        alt_err = err if arm == "direct" else ((matrix(arm) > 0) != gold)
        for name in names:
            w = (
                np.zeros_like(gold, dtype=float)
                if name == "none"
                else matrix("weight_" + name)
            )
            gain = (w * (err.astype(float) - alt_err)).mean(1)
            fixed = (w * (err & ~alt_err)).sum(1)
            broken = (w * (~err & alt_err)).sum(1)
            np.testing.assert_allclose(fixed - broken, 4 * gain)
            score = base + gain
            values[arm, name] = score
            extra_tokens = extra_prompts = 0.0
            if name in ("explicit", "requested"):
                extra_tokens += f.request_tokens.sum()
                extra_prompts += len(f)
            if arm == "tool":
                used = w.sum(1) > 0
                extra_prompts += used.sum()
                extra_tokens += matrix("binding_tokens")[used, 0].sum()
            if arm == "review":
                extra_prompts += w.sum()
                extra_tokens += (matrix("review_tokens") * w).sum()
            calls = w.sum() if arm in ("tool", "ideal") else 0
            rows.append(
                dict(
                    model=model,
                    arm=arm,
                    policy=name,
                    accuracy=score.mean(),
                    fixed=fixed.sum(),
                    broken=broken.sum(),
                    wrong_after=len(f) * (1 - score.mean()),
                    calls=calls,
                    extra_prompts=extra_prompts,
                    extra_tokens=extra_tokens,
                    base_tokens=f.direct_tokens.sum(),
                    **paired(gain),
                )
            )
            for i, (after, fix, loss) in enumerate(zip(score, fixed, broken)):
                cases.append(
                    dict(
                        model=model,
                        arm=arm,
                        policy=name,
                        task=f.task.iloc[4 * i],
                        stat=i // 16,
                        base=base[i],
                        accuracy=after,
                        fixed=fix,
                        broken=loss,
                    )
                )
    contrasts = []

    def add(key, a, b):
        contrasts.append(dict(model=model, contrast=key, **paired(a - b)))

    for arm in ["tool", "ideal", "review"]:
        v = values[arm, "margin"]
        for k in (
            ["random", "always"]
            if arm == "review"
            else ["random", "always", "first", "short", "long", "explicit"]
        ):
            add(arm + "_vs_" + k, v, values[arm, k])
        add(arm + "_vs_direct", v, base)
    add("tool_vs_review", values["tool", "margin"], values["review", "margin"])
    add("explicit_vs_random", values["tool", "explicit"], values["tool", "random"])
    leg = values["ideal", "margin"] - values["ideal", "random"]
    real = values["tool", "margin"] - values["tool", "random"]
    overlap = ((matrix("weight_margin") - 0.25) * (matrix("tool") != gold)).mean(1)
    np.testing.assert_allclose(leg - real, overlap, atol=1e-12)
    add("targeting_lost_to_tool_errors", leg, real)
    best = max(values["tool", k].mean() for k in ("random", "first", "long", "short"))
    gain = values["tool", "margin"].mean()
    passes = real.mean() >= 0.01 and gain > best and gain > base.mean()
    metrics = dict(
        model=model,
        contracts=len(base),
        correct_binding=(matrix("op")[:, 0] == matrix("chosen_op")[:, 0]).sum(),
        direct=base.mean(),
        tool_accuracy=values["tool", "always"].mean(),
        ideal_edge=leg.mean(),
        tool_edge=real.mean(),
        regret=overlap.mean(),
        targeted=gain,
        vs_best=gain - best,
        passed=bool(passes),
    )
    return rows, contrasts, cases, metrics


def main():
    outcomes_all = []
    results = [[] for _ in range(4)]
    for model in AUTHORS:
        f = outcomes(prepare(model))
        outcomes_all.append(f.assign(model=model))
        for dest, batch in zip(results, panel(f, model)):
            dest.extend(batch if isinstance(batch, list) else [batch])
    pd.concat(outcomes_all).to_csv(P / "items.csv", index=False, float_format="%.17g")
    for name, rows in zip(["policies", "contrasts", "contracts", "decision"], results):
        df = pd.DataFrame(rows)
        df.to_csv(P / (name + ".csv"), index=False, float_format="%.12g")
    print(df.round(4).to_string(index=False))
    print(
        "Proceed to independent replication" if df.passed.all() else "Stop after pilot"
    )


if __name__ == "__main__":
    main()
