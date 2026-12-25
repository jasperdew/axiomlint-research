"""Cross only the routing scores, leaving every candidate outcome unchanged."""

import json

import numpy as np

from attribution.panel import write
from crossover.design import top
from delegation.releases.tasks import P, execute, generate, reference
from delegation.tables import interval, pct, row, save
from delegation.transfer.evaluate import read
from delegation.transfer.tables import NAMES
from delegation.transfer.tasks import KEYS


def cross(pick, g):
    # Axes are pair, side, input.
    assert pick.shape == g.shape and pick.shape[1:] == (2, 4)
    gap = ((pick - pick[:, ::-1]) * g).mean((1, 2))
    identity = ((pick[:, 0] - pick[:, 1]) * (g[:, 0] - g[:, 1])).sum(1) / 8
    tv = np.abs(pick[:, 0] - pick[:, 1]).sum(1) / 2
    assert np.allclose(gap, identity) and (np.abs(gap) <= tv / 2 + 1e-12).all()
    return gap, tv


def evaluate(key, rows, projects, w):
    values = []
    for r, o in zip(rows, read(P / (key + ".csv")), strict=True):
        assert r["uid"] == o["uid"]
        assert int(o["choice"]) == int(np.argmax([float(o[l]) for l in "ABCD"]))
        choice = int(r["options"][int(o["choice"])])
        args = r["value"], r["anchor"]
        gold = reference(*args, r["op"])
        assert gold == execute(*args, r["op"])
        tool = execute(*args, choice)
        assert tool == reference(*args, choice)
        values.append(
            dict(
                model=key,
                **r,
                **{k: v for k, v in o.items() if k != "uid"},
                selected=choice,
                gold=int(gold),
                tool=int(tool),
            )
        )

    def a(k):
        return np.array([float(r[k]) for r in values]).reshape(-1, 2, 4)

    assert all(
        len(
            {
                tuple(
                    v[k]
                    for k in ("task", "choice", "A", "B", "C", "D", "binding_tokens")
                )
                for v in values[i : i + 4]
            }
        )
        == 1
        for i in range(0, len(values), 4)
    )
    direct = a("direct")
    sign = direct > 0
    gold = a("gold")
    assert np.all(gold[:, 0] + gold[:, 1] == 1)
    b = (sign == gold).astype(float)
    t = (a("tool") == gold).astype(float)
    g = t - b
    own = top(-abs(direct), 1)
    other = own[:, ::-1]
    gap, tv = cross(own, g)
    mass = (own * sign).sum(2, keepdims=True)
    size = sign.sum(2, keepdims=True)
    same = np.where(sign, mass, 1 - mass) / np.where(sign, size, 4 - size)
    lengths = a("direct_tokens")
    arms = {
        "own": own,
        "opposite": other,
        "shared": (other + own) / 2,
        "uniform": np.full_like(own, 0.25),
        "first": np.broadcast_to([1.0, 0.0, 0.0, 0.0], own.shape),
        "long": top(lengths, 1),
        "short": top(-lengths, 1),
        "same": same,
        "direct": np.zeros_like(own),
        "all": np.ones_like(own),
    }
    per = {}
    policies = []
    for ideal in [False, True]:
        after = np.ones_like(t) if ideal else t
        for arm, sel in arms.items():
            label = ("ideal_" if ideal else "") + arm
            fixes = sel * after * (1 - b)
            breaks = sel * (1 - after) * b
            final = b + fixes - breaks
            assert np.allclose(sel.sum(2), {"direct": 0, "all": 4}.get(arm, 1))
            per[label] = final.mean((1, 2))
            prompted = not ideal and arm != "direct"
            policies.append(
                dict(
                    model=key,
                    policy=label,
                    accuracy=final.mean(),
                    fixed=fixes.sum(),
                    broken=breaks.sum(),
                    remaining=final.size - final.sum(),
                    calls=int(round(sel.sum())),
                    bindings=int(prompted * len(rows) // 4),
                    binding_tokens=int(a("binding_tokens")[:, :, 0].sum())
                    if prompted
                    else 0,
                )
            )
    assert np.allclose(per["own"] - per["opposite"], gap)
    assert np.allclose(per["own"] - per["shared"], gap / 2)
    per.update(
        flip=(sign[:, 0] != sign[:, 1]).mean(1),
        route_tv=tv,
        exact_binding=(a("selected") == a("op")).mean((1, 2)),
        tool_errors=(1 - t).mean((1, 2)),
        raw_tokens=a("direct_tokens").sum((1, 2)),
        binding_tokens=a("binding_tokens")[:, :, 0].sum(1),
    )
    by_project = {k: arr.reshape(len(projects), 4).mean(1) for k, arr in per.items()}
    clusters = [
        dict(model=key, project=name, **{k: r[i] for k, r in by_project.items()})
        for i, name in enumerate(projects)
    ]
    intervals = []
    for arm in arms:
        if arm == "own":
            continue
        for prefix in ("", "ideal_"):
            diff = by_project[prefix + "own"] - by_project[prefix + arm]
            lo, hi = np.quantile(w @ diff, [0.025, 0.975])
            intervals.append(
                dict(
                    model=key,
                    contrast=prefix + arm,
                    edge=diff.mean(),
                    lo=lo,
                    hi=hi,
                    positive=int((diff > 1e-12).sum()),
                    negative=int((diff < -1e-12).sum()),
                )
            )
    for i, r in enumerate(values):
        for k, arr in arms.items():
            r["pick_" + k] = float(arr.flat[i])
    return intervals, policies, clusters, values


def decide(lookup):
    checks = {}
    for k in KEYS:
        for c in ("uniform", "opposite"):
            r = lookup[k, c]
            checks[k + "_" + c] = bool(
                r["edge"] > 0 if k == "q05" else r["edge"] >= 0.01 and r["lo"] > 0
            )
        if k != "q05":
            checks[k + "_shared"] = bool(lookup[k, "shared"]["edge"] >= 0.01)
            checks[k + "_direct"] = bool(lookup[k, "direct"]["edge"] > 0)
    return dict(
        decision="replicate" if all(checks.values()) else "stop", criteria=checks
    )


def main():
    rows = list(generate())
    projects = list(dict.fromkeys(r["project"] for r in rows))
    n = len(projects)
    assert n >= 36 and len(rows) == n * 32
    for i in range(0, len(rows), 8):
        for j in range(4):
            assert all(
                rows[i + j][k] == rows[i + j + 4][k]
                for k in ("project", "options", "value", "anchor", "call")
            )
    w = np.random.default_rng(51809).multinomial(n, np.full(n, 1 / n), 20000) / n
    result = [evaluate(k, rows, projects, w) for k in KEYS]
    tables = [[v for bundle in result for v in bundle[i]] for i in range(4)]
    for name, records in zip(
        ("contrasts", "policies", "project_results", "items"), tables
    ):
        write(P / (name + ".csv"), records)
    lookup = {(r["model"], r["contrast"]): r for r in tables[0]}
    decision = decide(lookup)
    print(decision)
    (P / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    save(
        "crossed",
        [
            row(label, *(interval(lookup[k, c], "edge") for k in KEYS))
            for label, c in [
                ("Uniform", "uniform"),
                ("Opposite", "opposite"),
                ("Shared", "shared"),
                ("Same answer", "same"),
                ("Ideal vs uniform", "ideal_uniform"),
                ("Ideal vs opposite", "ideal_opposite"),
            ]
        ],
    )
    save(
        "versions",
        [
            row(
                name,
                *(
                    pct(np.mean([r[c] for r in tables[2] if r["model"] == k]))
                    for c in (
                        "direct",
                        "own",
                        "all",
                        "exact_binding",
                        "flip",
                        "route_tv",
                    )
                ),
            )
            for k, name in zip(KEYS, NAMES)
        ],
    )


if __name__ == "__main__":
    main()
