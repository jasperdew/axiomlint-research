"""Frozen matched-budget contrasts. Run once at phase 1, conditionally pool at phase 2."""

import csv
import json
import sys

import numpy as np

from attribution.panel import write
from crossover.design import top
from delegation.tasks import generate as pilot
from delegation.transfer.tasks import (
    KEYS,
    PANELS,
    N,
    P,
    execute,
    generate,
    reference,
    sources,
)

CONTROLS = ("random", "first", "long", "short", "ridge")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def matrix(rows):
    return np.array(
        [
            [
                len(s),
                sum(c.isdigit() for c in s),
                sum(c.isalpha() for c in s),
                s.count("-"),
                s.count(" "),
                len(set(s)),
                s.count(","),
                sum(c.isupper() for c in s),
            ]
            for s in (r["call"] for r in rows)
        ],
        float,
    )


def train(key, rows):
    old = list(pilot())
    records = read(P.parent / "items.csv")
    targets = []
    for a in KEYS[:2] if key == "q05" else (key,):
        r = [v for v in records if v["model"] == a]
        assert [v["uid"] for v in r] == [v["uid"] for v in old]
        targets.append(
            [
                int(v["tool"] == v["gold"])
                - int((float(v["direct"]) > 0) == bool(int(v["gold"])))
                for v in r
            ]
        )
    x = matrix(old)
    center = x.mean(0)
    scale = x.std(0)
    scale[scale == 0] = 1
    x = (x - center) / scale
    y = np.mean(targets, axis=0)
    beta = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean()))
    return np.round((matrix(rows) - center) / scale @ beta + y.mean(), 12)


def data(key, phase):
    records = []
    for p in range(1, phase + 1):
        for r, v in zip(
            read(P / f"cases_{p}.csv"), read(P / f"{key}_{p}.csv"), strict=True
        ):
            assert r["uid"] == v["uid"]
            assert int(v["choice"]) == int(np.argmax([float(v[l]) for l in "ABCD"]))
            assert bool(v["reverse"]) == (r["variant"] == "True")
            records.append({**r, **v})
    return sorted(records, key=lambda r: (PANELS.index(r["domain"]), r["uid"]))


def prepare(p):
    norm, paths = sources()
    cases = []
    for r in generate(p, norm, paths):
        args = r["domain"], r["value"], r["anchor"], r["op"]
        gold = reference(*args, norm)
        assert gold == execute(*args)
        cases.append(dict(**r, gold=int(gold)))
    write(P / f"cases_{p}.csv", cases)


def weights(n):
    rng = np.random.default_rng(250918)
    return np.hstack([rng.multinomial(n, np.full(n, 1 / n), 20000) for _ in PANELS]) / (
        3 * n
    )


def analyze(key, phase, w):
    rows = data(key, phase)
    n = len(rows) // 12

    def vec(k, default=0):
        return np.array([float(r[k] or default) for r in rows]).reshape(-1, 4)

    for i in range(0, len(rows), 4):
        assert (
            len(
                {
                    tuple(
                        r[k]
                        for k in (
                            "task",
                            "choice",
                            "A",
                            "B",
                            "C",
                            "D",
                            "options",
                            "spec",
                            "binding_tokens",
                        )
                    )
                    for r in rows[i : i + 4]
                }
            )
            == 1
        )
    assert (
        len(set(r["uid"] for r in rows))
        == len(rows)
        == 12 * sum(N[p] for p in range(1, phase + 1))
    )
    gold = vec("gold")
    direct = vec("direct")
    length = vec("direct_tokens")
    review = vec("review", np.nan)
    ridge = train(key, rows).reshape(-1, 4)
    fixed = np.eye(4)[np.zeros(3 * n, int)]
    policies = {
        "margin": top(-abs(direct), 1),
        "random": fixed * 0.0 + 0.25,
        "first": fixed,
        "long": top(length, 1),
        "short": top(-length, 1),
        "ridge": top(ridge, 1),
    }
    assert all(np.allclose(x.sum(1), 1) for x in policies.values())
    chosen = np.eye(4)[np.argmin(abs(direct), axis=1)]
    assert np.array_equal(np.isfinite(review), chosen.astype(bool))
    for i, r in enumerate(rows):
        r["selected"] = int(r["options"][int(r["choice"])])
        args = r["domain"], r["value"], r["anchor"]
        assert execute(*args, int(r["op"])) == bool(int(r["gold"]))
        r["tool"] = int(execute(*args, r["selected"]))
        r["forecast"] = float(ridge.flat[i])
        r.update({"pick_" + k: float(a.flat[i]) for k, a in policies.items()})
    tool = vec("tool")
    b = ((direct > 0) == gold).astype(float)
    t = (tool == gold).astype(float)
    corr = vec("op") == vec("selected")
    assert np.all(t[corr] == 1)
    final = {}
    costs = []

    def record(label, sel, after, binding=True, attempts=True):
        fixes = sel * after * (1 - b)
        breaks = sel * (1 - after) * b
        final[label] = (b + fixes - breaks).mean(1)
        prompts = 3 * n if binding or label == "review" else 0
        tokens = (
            vec("binding_tokens")[:, 0].sum()
            if binding
            else vec("review_tokens").sum()
            if label == "review"
            else 0
        )
        costs.append(
            dict(
                model=key,
                policy=label,
                accuracy=final[label].mean(),
                fixes=fixes.sum(),
                breaks=breaks.sum(),
                remaining=(1 - final[label]).sum() * 4,
                calls=sel.sum() if attempts else 0,
                prompts=prompts,
                tokens=int(tokens),
            )
        )

    for k, s in policies.items():
        record(k, s, t)
        record("ideal_" + k, s, np.ones_like(t), False)
    record("all", np.ones_like(t), t)
    record("direct", np.zeros_like(t), b, False, False)
    record("review", chosen, ((review > 0) == gold).astype(float), False, False)
    primary = final["margin"]
    gaps = {k: primary - final[k] for k in (*CONTROLS, "direct", "review", "all")}
    gaps["ideal_random"] = final["ideal_margin"] - final["ideal_random"]
    gaps["tool_error_targeting"] = gaps["ideal_random"] - gaps["random"]
    gaps["failure_random"] = 0.9 * gaps["random"]
    draws = w @ np.stack(list(gaps.values()), axis=1)
    intervals = []
    for i, (k, g) in enumerate(gaps.items()):
        lo, hi, upper = np.quantile(draws[:, i], [0.025, 0.975, 0.9])
        intervals.append(
            dict(
                model=key,
                contrast=k,
                edge=g.mean(),
                lo=lo,
                hi=hi,
                upper90=upper,
                **dict(zip(PANELS, g.reshape(3, n).mean(1))),
            )
        )
    rev = vec("reverse", np.nan)
    stats = []
    for j, d in enumerate(PANELS):
        ix = slice(j * n, (j + 1) * n)
        v = rev[ix]
        mask = np.isfinite(v).all(1)
        assert mask.sum() == n // 4
        v = v[mask]
        alt = top(-abs(v), 1)
        rb = ((v > 0) == gold[ix][mask]).astype(float)
        edge = ((alt - 0.25) * (t[ix][mask] - rb)).mean()
        stats.append(
            dict(
                model=key,
                domain=d,
                suites=n,
                constant=int((np.ptp(gold[ix], axis=1) == 0).sum()),
                true_rate=gold[ix].mean(),
                direct=b[ix].mean(),
                binding=corr[ix].mean(),
                tool=t[ix].mean(),
                bad_binding_still_right=int(t[ix][~corr[ix]].sum()),
                random=final["random"][ix].mean(),
                margin=primary[ix].mean(),
                edge=gaps["random"][ix].mean(),
                ideal_edge=gaps["ideal_random"][ix].mean(),
                paired_original=gaps["random"][ix][mask].mean(),
                reversed_edge=edge,
                answer_flips=((v > 0) != (direct[ix][mask] > 0)).mean(),
                route_changes=(
                    1 - np.minimum(alt, policies["margin"][ix][mask]).sum(1)
                ).mean(),
            )
        )
    return intervals, costs, stats, [dict(model=key, **r) for r in rows]


def decide(phase, intervals, costs):
    lookup = {(r["model"], r["contrast"]): r for r in intervals}
    primary = [lookup[k, "random"] for k in KEYS[:2]]
    futile = any(r["edge"] <= 0 and r["upper90"] < 0.01 for r in primary) or all(
        r["edge"] <= 0 for r in primary
    )
    if phase == 1:
        return dict(
            stop=bool(futile), decision="stop_futility" if futile else "continue"
        )
    checks = {}
    for k in KEYS[:2]:
        for c in CONTROLS:
            r = lookup[k, c]
            checks[k + "_" + c] = bool(r["edge"] >= 0.01 and r["lo"] > 0)
        checks[k + "_gain"] = bool(lookup[k, "direct"]["edge"] > 0)
        checks[k + "_panels"] = bool(
            sum(lookup[k, "random"][d] > 0 for d in PANELS) >= 2
        )
        checks[k + "_matched"] = (
            len(
                {
                    (r["calls"], r["prompts"], r["tokens"])
                    for r in costs
                    if r["model"] == k and r["policy"] in ("margin", *CONTROLS)
                }
            )
            == 1
        )
    checks["holdout"] = bool(lookup["q05", "random"]["edge"] > 0)
    return dict(
        stop=not all(checks.values()),
        decision="replicate" if all(checks.values()) else "stop_final",
        criteria=checks,
    )


def main(p):
    assert p in N
    if p == 2:
        assert json.loads((P / "decision_1.json").read_text())["decision"] == "continue"
    w = weights(sum(N[j] for j in range(1, p + 1)))
    out = [analyze(k, p, w) for k in KEYS]
    tables = [[r for bundle in out for r in bundle[i]] for i in range(4)]
    for name, table in zip(("contrasts", "policies", "panels", "items"), tables):
        write(P / f"{name}_{p}.csv", table)
    result = decide(p, *tables[:2])
    (P / f"decision_{p}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(int(sys.argv[2]))
    else:
        main(int(sys.argv[1]))
