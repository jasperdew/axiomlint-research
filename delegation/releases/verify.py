"""Recompute deployment and crossed results using scalar selection and integer tuples."""

import statistics
from collections import Counter

from delegation.releases.tasks import P, reference
from delegation.transfer.evaluate import read
from delegation.transfer.tasks import KEYS
from delegation.transfer.verify import choices, close


def calc(g, idx, ideal=False):
    diffs = []
    for i in idx:
        r = g[i]
        b = (float(r["direct"]) > 0) == bool(int(r["gold"]))
        t = ideal or r["gold"] == r["tool"]
        diffs.append(int(t) - int(b))
    return statistics.mean(diffs) if diffs else 0


def check():
    data = read(P / "items.csv")
    summaries = read(P / "policies.csv")
    intervals = read(P / "contrasts.csv")
    clusters = read(P / "project_results.csv")
    for k in KEYS:
        items = [r for r in data if r["model"] == k]
        assert len(set(r["uid"] for r in items)) == len(items)
        for r in items:
            assert int(r["choice"]) == "ABCD".index(
                max("ABCD", key=lambda l: float(r[l]))
            )
            assert r["selected"] == r["options"][int(r["choice"])]
            for op, field in [("selected", "tool"), ("op", "gold")]:
                assert reference(r["value"], r["anchor"], int(r[op])) == int(r[field])
        for i in range(0, len(items), 32):
            subset = items[i : i + 32]
            assert len({r["project"] for r in subset}) == 1
            assert Counter(r["options"].index(r["op"]) for r in subset[::4]) == Counter(
                {n: 2 for n in range(4)}
            )
        suites = [items[i : i + 4] for i in range(0, len(items), 4)]
        for policy in [r for r in summaries if r["model"] == k]:
            tag = policy["policy"]
            base = tag.removeprefix("ideal_")
            ideal = base != tag
            scores = []
            for j, g in enumerate(suites):
                inv = suites[j ^ 1]
                assert [r["value"] for r in g] == [r["value"] for r in inv]
                raw = sum((float(r["direct"]) > 0) == bool(int(r["gold"])) for r in g)
                m = choices(g, "margin")
                other = choices(inv, "margin")
                if base == "shared":
                    gain = 0.5 * (calc(g, m, ideal) + calc(g, other, ideal))
                elif base == "same":
                    gain = statistics.mean(
                        calc(
                            g,
                            [
                                i
                                for i in range(4)
                                if (float(g[i]["direct"]) > 0)
                                == (float(g[t]["direct"]) > 0)
                            ],
                            ideal,
                        )
                        for t in m
                    )
                elif base == "opposite":
                    gain = calc(g, other, ideal)
                elif base == "own":
                    gain = calc(g, m, ideal)
                elif base == "uniform":
                    gain = calc(g, range(4), ideal)
                elif base == "all":
                    gain = 4 * calc(g, range(4), ideal)
                else:
                    gain = calc(g, choices(g, base), ideal)
                scores.append((raw + gain) / 4)
            close(statistics.mean(scores), policy["accuracy"])
            close((1 - statistics.mean(scores)) * len(items), policy["remaining"])
            close(len(suites) * {"all": 4, "direct": 0}.get(base, 1), policy["calls"])
            close(len(suites) * int(not ideal and base != "direct"), policy["bindings"])
            for i, r in enumerate([r for r in clusters if r["model"] == k]):
                assert r["project"] == suites[i * 8][0]["project"]
                close(statistics.mean(scores[i * 8 : i * 8 + 8]), r[tag])
        lookup = {
            r["policy"]: float(r["accuracy"]) for r in summaries if r["model"] == k
        }
        for c in [r for r in intervals if r["model"] == k]:
            label = c["contrast"]
            close(
                lookup["ideal_own" if label.startswith("ideal_") else "own"]
                - lookup[label],
                c["edge"],
            )
        print(k, len(items), "answers and 20 policy totals verified")


if __name__ == "__main__":
    check()
