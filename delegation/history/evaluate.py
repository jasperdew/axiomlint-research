"""Hold answers and tool bindings fixed, cross both the selecting author and rule."""

import json

import numpy as np

from attribution.panel import write
from crossover.design import top
from delegation.history.tasks import P, execute, generate, reference
from delegation.tables import interval, pct, row, save
from delegation.transfer.evaluate import read

AUTHORS = ("llama", "q15")


def locked(lookup):
    def passes(k, c):
        q = lookup[k, c]
        return bool(q["edge"] >= 0.01 and q["lo"] > 0)

    rule = all(
        passes(k, "uniform")
        and passes(k, "opposite")
        and lookup[k, "direct"]["edge"] > 0
        for k in AUTHORS
    )
    author = (
        all(passes(k, "peer") for k in AUTHORS) and lookup["joint", "peer"]["lo"] > 0
    )
    return dict(
        rule_sensitive=bool(rule),
        both_peer_checks=bool(author),
        author_specific=bool(rule and author),
        further_collection=False,
    )


def crossed_priorities(m):
    own = top(-abs(m), 1)
    return dict(
        own=own,
        opposite=own[:, :, ::-1],
        peer=own[::-1],
        peer_opposite=own[::-1, :, ::-1],
        uniform=np.full_like(own, 0.25),
        direct=np.zeros_like(own),
        all=np.ones_like(own),
    )


def main():
    rows = list(generate())
    names = list(dict.fromkeys(r["project"] for r in rows))
    n = len(names)
    assert n >= 36 and len(rows) == n * 16
    allrows = []
    for key in AUTHORS:
        for r, v in zip(rows, read(P / (key + ".csv")), strict=True):
            assert r["uid"] == v["uid"] and int(v["choice"]) == int(
                np.argmax([float(v[l]) for l in "ABCD"])
            )
            op = int(r["options"][int(v["choice"])])
            args = r["value"], r["anchor"]
            gold = reference(*args, r["op"])
            tool = execute(*args, op)
            assert gold == execute(*args, r["op"]) and tool == reference(*args, op)
            allrows.append(
                {
                    **r,
                    **v,
                    "model": key,
                    "selected": op,
                    "gold": int(gold),
                    "tool": int(tool),
                }
            )

    def array(col):
        return np.array([float(r[col]) for r in allrows]).reshape(2, 2 * n, 2, 4)

    gold = array("gold")
    assert np.all(gold.sum(3) == 2) and np.all(gold.sum(2) == 1)
    b = ((array("direct") > 0) == gold).astype(float)
    via = (array("tool") == gold).astype(float)
    arms = crossed_priorities(array("direct"))
    for j, r in enumerate(allrows):
        for label, sel in arms.items():
            r["pick_" + label] = float(sel.flat[j])
    write(P / "items.csv", allrows)
    outcomes = {}
    policies = []
    for ideal, t in [("", via), ("ideal_", np.ones_like(via))]:
        for label, sel in arms.items():
            tag = ideal + label
            fixes = sel * (1 - b) * t
            breaks = sel * b * (1 - t)
            result = b + fixes - breaks
            outcomes[tag] = result.reshape(2, n, 16).mean(2)
            for i, k in enumerate(AUTHORS):
                policies.append(
                    dict(
                        model=k,
                        policy=tag,
                        accuracy=result[i].mean(),
                        repairs=fixes[i].sum(),
                        broken=breaks[i].sum(),
                        remaining=(1 - result[i]).sum(),
                        calls=sel[i].sum(),
                        bindings=int(not ideal and label != "direct") * n * 4,
                    )
                )
        delta = (arms["own"][0] - arms["own"][1]) * ((t - b)[0] - (t - b)[1])
        assert np.allclose(
            delta.reshape(n, 16).mean(1) / 2,
            (outcomes[ideal + "own"] - outcomes[ideal + "peer"]).mean(0),
        )
    write(P / "policies.csv", policies)
    by = []
    for i, k in enumerate(AUTHORS):
        for j, name in enumerate(names):
            by.append(
                dict(
                    model=k,
                    project=name,
                    **{tag: v[i, j] for tag, v in outcomes.items()},
                )
            )
    write(P / "project_results.csv", by)
    boot = np.random.default_rng(191221).multinomial(n, np.full(n, 1 / n), 20000) / n
    contrasts = []
    for tag in outcomes:
        pfx = "ideal_" if tag.startswith("ideal_") else ""
        if tag == pfx + "own":
            continue
        d = outcomes[pfx + "own"] - outcomes[tag]
        for k, v in zip((*AUTHORS, "joint"), [d[0], d[1], d.mean(0)]):
            lo, hi = np.quantile(boot @ v, [0.025, 0.975])
            contrasts.append(
                dict(
                    model=k,
                    contrast=tag,
                    edge=v.mean(),
                    lo=lo,
                    hi=hi,
                    wins=int((v > 1e-12).sum()),
                    losses=int((v < -1e-12).sum()),
                )
            )
    write(P / "contrasts.csv", contrasts)
    lookup = {(r["model"], r["contrast"]): r for r in contrasts}
    result = locked(lookup)
    print(result)
    (P / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    save(
        "history",
        [
            row(label, *(interval(lookup[k, c], "edge") for k in (*AUTHORS, "joint")))
            for label, c in [
                ("Uniform", "uniform"),
                ("Opposite", "opposite"),
                ("Peer", "peer"),
                ("Peer opposite", "peer_opposite"),
                ("Ideal vs peer", "ideal_peer"),
                ("Direct", "direct"),
            ]
        ],
    )
    save(
        "history_acc",
        [
            row(
                label,
                *(
                    pct(outcomes[c][i].mean())
                    for c in ("direct", "uniform", "opposite", "peer", "own", "all")
                ),
                pct((array("selected")[i] == array("op")[i]).mean()),
            )
            for i, label in enumerate(("Llama 3B", "Qwen 1.5B"))
        ],
    )


if __name__ == "__main__":
    main()
