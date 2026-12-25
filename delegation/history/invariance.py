"""Structural audit of the no-equality panel, without fitting or selecting a policy."""

from collections import Counter

from delegation.history.tasks import P, generate, reference
from delegation.transfer.evaluate import read
from delegation.transfer.verify import close


def audit():
    rows = list(generate())
    for i in range(0, len(rows), 4):
        suite = rows[i : i + 4]
        for op in range(4):
            mismatch = {
                reference(r["value"], r["anchor"], op)
                != reference(r["value"], r["anchor"], r["op"])
                for r in suite
            }
            assert len(mismatch) == 1
    counts = Counter()
    for i, r in enumerate(read(P / "items.csv")):
        if i % 4 == 0:
            previous = r["selected"]
            counts[r["model"]] += int(r["gold"] != r["tool"])
        assert previous == r["selected"]
    contrasts = {(r["model"], r["contrast"]): r for r in read(P / "contrasts.csv")}
    for k in ("llama", "q15", "joint"):
        for control in ("uniform", "peer", "opposite", "peer_opposite"):
            for name in ("edge", "lo", "hi"):
                close(
                    contrasts[k, control][name], contrasts[k, "ideal_" + control][name]
                )
    policies = {(r["model"], r["policy"]): r for r in read(P / "policies.csv")}
    for k, n in counts.items():
        close(
            float(policies[k, "ideal_own"]["accuracy"])
            - float(policies[k, "own"]["accuracy"]),
            n / 768,
        )
        close(float(policies[k, "all"]["remaining"]), 4 * n)
    return dict(counts)


if __name__ == "__main__":
    print("Reversed suites", audit())
