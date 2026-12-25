"""Secondary endpoints and post hoc stress tests from frozen measurements."""

import numpy as np
import pandas as pd
from followup.analysis import P, MODELS, data, error, interval, weights, flags, queue
from followup.generated import classify
import json


def auc_ci(t, name):
    # Reweight every ordered positive-negative pair by the two cluster multiplicities.
    idx = pd.factorize(t.project)[0]
    pos = t.poor.to_numpy() == 1
    v = t[name].to_numpy()
    a = v[pos, None] - v[~pos]
    n = idx.max() + 1
    p = np.eye(n)[idx[pos]]
    q = np.eye(n)[idx[~pos]]
    numerator = p.T @ ((a > 0) + 0.5 * (a == 0)) @ q
    denominator = np.outer(p.sum(axis=0), q.sum(axis=0))
    rng = np.random.default_rng(10881)
    w = rng.multinomial(n, [1 / n] * n, 20000)
    total = (w @ denominator * w).sum(1)
    valid = total > 0
    z = (w @ numerator * w).sum(1)[valid] / total[valid]
    if not valid.any():
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, draws=0)
    return dict(
        mean=numerator.sum() / denominator.sum(),
        lo=np.quantile(z, 0.025),
        hi=np.quantile(z, 0.975),
        draws=valid.sum(),
    )


def generation(model):
    raw = json.loads((P / f"generated_{model}.json").read_text())
    rows = pd.DataFrame([r for i, s in enumerate(raw) for r in classify(i, s)])
    g = pd.read_csv(P / f"generated_{model}.csv")
    for col in rows:
        pd.testing.assert_series_equal(
            rows[col].convert_dtypes(), g[col].convert_dtypes(), check_dtype=False
        )
    z = g[g.status == "valid"].copy()
    y = (z.answer != z.gold).astype(float)
    sign = 2 * z.answer.astype(int) - 1
    k = len(z) // 4
    s = z.score
    r = s.groupby(z.task).transform("mean")
    scores = dict(
        random=s * 0,
        raw=-s * sign,
        uncertain=-abs(s),
        local=abs(s).groupby(z.task).transform("mean") - abs(s),
        signed=(r - s) * sign,
    )
    return dict(
        model=model,
        slots=len(g),
        valid=len(z),
        errors=y.sum(),
        k=k,
        **{m: weights(a, k) @ y for m, a in scores.items()},
        **{
            k: (g.status == k).sum()
            for k in [
                "missing",
                "duplicate",
                "malformed",
                "out_of_domain",
                "unscorable",
                "non_boolean",
            ]
        },
    )


def stress(x):
    # Vary exactly one neighbor of a target, keeping s_i and y_i fixed.
    for name, g in x.groupby("task"):
        if len(g) < 3:
            continue
        s = g.base.to_numpy()
        y = error(g).to_numpy()
        sign = 2 * (s > 0).astype(int) - 1
        for i in range(len(s)):
            scores = []
            priority = []
            for j in range(len(s)):
                if i == j:
                    continue
                keep = np.arange(len(s)) != j
                z = sign * (s[keep].mean() - s)
                scores.append(z[i])
                priority.append(weights(z[keep], 1)[i - (j < i)])
            yield dict(
                project=g.project.iloc[0],
                fingerprint=g.fingerprint.iloc[i],
                n=len(g),
                wrong=y[i],
                range=np.ptp(scores),
                cross=min(scores) <= 0 < max(scores),
                priority_change=np.ptp(priority),
            )


def main():
    stats = []
    routes = []
    checks = []
    contexts = []
    coverage = []
    sensitivity = []
    for model in MODELS:
        t = pd.read_csv(P / "validation_tasks.csv").query("model==@model")
        for col in [
            "static",
            "plus_wording",
            "flips",
            "instability",
            "dispersion",
            "consensus",
        ]:
            stats.append(
                dict(
                    model=model,
                    predictor=col,
                    poor=t.poor.sum(),
                    tasks=len(t),
                    **auc_ci(t, col),
                )
            )
        r = pd.read_csv(P / "validation_routes.csv").query("model==@model")
        rr = r.pivot(index="project", columns="rule", values="lookup_hits")
        for m, g in r.groupby("rule"):
            row = dict(
                model=model,
                rule=m,
                **g[
                    [
                        "initial_hits",
                        "remaining",
                        "candidates",
                        "calls",
                        "lookup_hits",
                        "unnecessary",
                        "missed",
                        "peer_net",
                        "peer_harm",
                        "peer_remaining",
                    ]
                ].sum(),
            )
            row.update(
                interval(
                    (g.lookup_hits.to_numpy() - rr.loc[g.project, "raw"].to_numpy())
                    / g.calls.to_numpy()
                )
                if m != "all"
                else {}
            )
            routes.append(row)
        d = data("validation", model)
        a = d.merge(
            pd.read_csv(P / "checks.csv"), on="fingerprint", validate="one_to_one"
        )
        for project, x in a.groupby("project"):
            if len(x) < 4:
                continue
            base, w = queue(x)
            supported = x.reference.notna().to_numpy()
            y = error(x).to_numpy()
            for rule in ["signed", "local", "raw"]:
                checks.append(
                    dict(
                        model=model,
                        project=project,
                        rule=rule,
                        checked=supported.sum(),
                        checker_hits=y @ supported,
                        selected_supported=w[rule] @ supported,
                        confirmed_selected=w[rule] @ (y * supported),
                    )
                )
        for split in ["dev", "validation"]:
            v = data(split, model)
            for record in stress(v):
                contexts.append(dict(model=model, split=split, **record))
            for project, x in v.groupby("project"):
                coverage.append(
                    dict(
                        model=model,
                        split=split,
                        project=project,
                        n=len(x),
                        functions=x.task.nunique(),
                        singleton=(flags(x) == "singleton").sum(),
                        homogeneous=(flags(x) == "homogeneous").sum(),
                        constant=((x.base > 0).groupby(x.task).nunique() == 1).sum(),
                        errors=error(x).sum(),
                        reword_flips=((x.base > 0) != (x.reword > 0)).sum(),
                        positive=(x.base > 0).sum(),
                    )
                )
        q = pd.read_csv(P / "validation_projects.csv").query("model==@model")
        for method in ["signed", "raw", "local", "shrink", "same_sign", "peer"]:
            for comparator in ["raw", "local", "random"]:
                delta = q[method] - q[comparator]
                leave = (delta.sum() - delta) / (len(delta) - 1)
                sensitivity.append(
                    dict(
                        model=model,
                        method=method,
                        comparator=comparator,
                        wins=(delta > 1e-8).sum(),
                        losses=(delta < -1e-8).sum(),
                        loo_min=leave.min(),
                        loo_max=leave.max(),
                        **interval(delta),
                    )
                )
    for name, rows in [
        ("prediction", stats),
        ("routing", routes),
        ("checker", checks),
        ("neighbors", contexts),
        ("coverage", coverage),
        ("sensitivity", sensitivity),
        ("generation", [generation(m) for m in MODELS]),
    ]:
        result = pd.DataFrame(rows)
        result.to_csv(P / f"{name}.csv", index=False, float_format="%.10g")
        if name in ["prediction", "routing", "generation"]:
            print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
