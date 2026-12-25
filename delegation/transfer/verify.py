"""Independent scalar replay of the archived transfer outcomes and decision inputs."""

import itertools
import json
import math
import statistics
import sys
from collections import Counter

from delegation.transfer.evaluate import CONTROLS, decide, read
from delegation.transfer.tasks import KEYS, PANELS, N, P, execute, reference


def close(x, y):
    if not math.isclose(float(x), float(y), abs_tol=1e-10):
        raise ValueError((x, y))


def choices(group, rule):
    if rule == "random":
        return range(4)
    if rule == "first":
        return [0]
    if rule == "all":
        return list(range(4))
    if rule == "direct":
        return []
    if rule == "review":
        return [choices(group, "margin")[0]]

    def score(i):
        r = group[i]
        if rule == "margin":
            return -abs(float(r["direct"]))
        if rule == "ridge":
            return float(r["forecast"])
        if rule == "short":
            return -int(r["direct_tokens"])
        if rule == "long":
            return int(r["direct_tokens"])
        raise ValueError(rule)

    high = max(map(score, range(4)))
    return [i for i in range(4) if score(i) == high]


def replay(phase):
    items = read(P / f"items_{phase}.csv")
    costs = read(P / f"policies_{phase}.csv")
    contrasts = read(P / f"contrasts_{phase}.csv")
    stats = read(P / f"panels_{phase}.csv")
    all_n = sum(N[p] for p in range(1, phase + 1))
    for key in KEYS:
        records = [r for r in items if r["model"] == key]
        assert len(records) == 12 * all_n
        assert len(set(r["uid"] for r in records)) == len(records)
        suites = [
            list(rr) for _, rr in itertools.groupby(records, key=lambda r: r["task"])
        ]
        assert all(len(g) == 4 for g in suites)
        for d in PANELS:
            subset = [g for g in suites if g[0]["domain"] == d]
            slots = Counter(
                (r["op"], r["options"].index(r["op"])) for r in (g[0] for g in subset)
            )
            assert len(slots) == 16 and set(slots.values()) == {all_n // 16}
            if d != "date":
                assert len({r["value"] for g in subset for r in g}) == all_n * 4
        for r in records:
            args = r["domain"], r["value"], r["anchor"]
            assert execute(*args, int(r["op"])) == bool(int(r["gold"]))
            assert r["selected"] == r["options"][int(r["choice"])]
            if r["domain"] != "unicode":
                assert reference(*args, int(r["selected"]), {}) == bool(int(r["tool"]))
            else:
                assert execute(*args, int(r["selected"])) == bool(int(r["tool"]))
        scores = {}
        for policy in (r for r in costs if r["model"] == key):
            name = policy["policy"]
            base = name.removeprefix("ideal_")
            bound = name != base
            direct = base == "direct"
            review = base == "review"
            python = not (direct or review)
            correct = []
            fixes = broken = tokens = 0
            for g in suites:
                sel = choices(g, base)
                if python and not bound:
                    tokens += int(g[0]["binding_tokens"])
                if review:
                    tokens += int(g[sel[0]]["review_tokens"])
                value = 0
                for i, r in enumerate(g):
                    b = (float(r["direct"]) > 0) == bool(int(r["gold"]))
                    value += b
                    if i not in sel:
                        continue
                    fraction = 1 if base == "all" else 1 / len(sel)
                    t = bound or r["tool"] == r["gold"]
                    if review:
                        t = (float(r["review"]) > 0) == bool(int(r["gold"]))
                    value += fraction * (t - b)
                    fixes += fraction * (t and not b)
                    broken += fraction * (b and not t)
                correct.append(value / 4)
            scores[name] = correct
            close(statistics.mean(correct), policy["accuracy"])
            close((1 - statistics.mean(correct)) * len(records), policy["remaining"])
            close(fixes, policy["fixes"])
            close(broken, policy["breaks"])
            close(tokens, policy["tokens"])
            close(len(suites) * (not bound and not direct), policy["prompts"])
            close(len(suites) * python * (4 if base == "all" else 1), policy["calls"])
        assert len(scores) == 15
        for control in (*CONTROLS, "direct", "review", "all", "ideal_random"):
            primary = "ideal_margin" if control == "ideal_random" else "margin"
            pairs = [a - b for a, b in zip(scores[primary], scores[control])]
            row = next(
                r for r in contrasts if r["model"] == key and r["contrast"] == control
            )
            close(statistics.mean(pairs), row["edge"])
            for i, d in enumerate(PANELS):
                close(statistics.mean(pairs[i * all_n : (i + 1) * all_n]), row[d])
                panel = next(r for r in stats if r["model"] == key and r["domain"] == d)
                if control == "random":
                    close(row[d], panel["edge"])
    cast = [
        {k: float(v) if k not in ("model", "contrast") else v for k, v in r.items()}
        for r in contrasts
    ]
    assert decide(phase, cast, costs) == json.loads(
        (P / f"decision_{phase}.json").read_text()
    )
    print(
        "Verified", len(costs), "policies on", len(items), "model answers, phase", phase
    )


if __name__ == "__main__":
    replay(int(sys.argv[1]))
