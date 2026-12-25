"""Enumerate the two crossed selectors independently from each target's answers."""

from statistics import mean

from delegation.history.tasks import P, reference
from delegation.transfer.evaluate import read
from delegation.transfer.verify import choices, close


def main():
    data = read(P / "items.csv")
    keys = ("llama", "q15")
    groups = {}
    for k in keys:
        rows = [r for r in data if r["model"] == k]
        assert len(rows) == 768 and len({r["uid"] for r in rows}) == 768
        groups[k] = [rows[i : i + 4] for i in range(0, len(rows), 4)]
        for r in rows:
            assert r["options"][int(r["choice"])] == r["selected"]
            for op, field in [("selected", "tool"), ("op", "gold")]:
                assert int(r[field]) == reference(r["value"], r["anchor"], int(r[op]))
    project = read(P / "project_results.csv")
    acc = {}
    for policy in read(P / "policies.csv"):
        key = policy["model"]
        tag = policy["policy"]
        base = tag.removeprefix("ideal_")
        peer = keys[1 - keys.index(key)] if "peer" in base else key
        expected = []
        fixed = broken = 0
        for i, suite in enumerate(groups[key]):
            selector = groups[peer][i ^ int("opposite" in base)]
            assert [r["value"] for r in selector] == [r["value"] for r in suite]
            pick = choices(
                selector,
                {"uniform": "random", "all": "all", "direct": "direct"}.get(
                    base, "margin"
                ),
            )
            total = 0
            for j, r in enumerate(suite):
                b = (float(r["direct"]) > 0) == bool(int(r["gold"]))
                t = tag != base or r["tool"] == r["gold"]
                prob = (1.0 if base == "all" else 1 / len(pick)) if j in pick else 0
                close(prob, r["pick_" + base])
                total += b + prob * (t - b)
                fixed += prob * (t and not b)
                broken += prob * (b and not t)
            expected.append(total / 4)
        close(fixed, policy["repairs"])
        close(broken, policy["broken"])
        close(mean(expected), policy["accuracy"])
        acc[key, tag] = mean(expected)
        for i, r in enumerate([r for r in project if r["model"] == key]):
            assert groups[key][4 * i][0]["project"] == r["project"]
            close(mean(expected[4 * i : 4 * i + 4]), r[tag])
    for c in read(P / "contrasts.csv"):
        tag = c["contrast"]
        own = "ideal_own" if tag.startswith("ideal_") else "own"
        models = keys if c["model"] == "joint" else (c["model"],)
        close(mean(acc[k, own] - acc[k, tag] for k in models), c["edge"])
    print("Verified 28 crossed deployment policies on 1,536 decisions")


if __name__ == "__main__":
    main()
