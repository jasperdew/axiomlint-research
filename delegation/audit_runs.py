"""Audit input counts, label encodings and measured work for every frozen run."""

import json
from pathlib import Path

from delegation.releases.tasks import generate
from delegation.transfer.evaluate import read
from delegation.transfer.tasks import KEYS

P = Path(__file__).parent


def main():
    n = len(list(generate()))
    groups = []
    for key in KEYS:
        if key != "q05":
            groups.append((P / "history" / key, dict(direct=768, binding=192)))
            groups.append(
                (P / key, dict(direct=512, review=512, request=512, binding=128))
            )
        for phase, b in [(1, 768), (2, 1152)]:
            groups.append(
                (
                    P / "transfer" / f"{key}_{phase}",
                    dict(direct=b, binding=b // 4, review=b // 4, reverse=b // 4),
                )
            )
        groups.append((P / "releases" / key, dict(direct=n, binding=n // 4)))
    tools = total = tokens = flips = direct = 0
    seconds = worst = 0.0
    for prefix, expected in groups:
        meta = json.loads(prefix.with_suffix(".json").read_text())
        rows = read(prefix.with_suffix(".csv"))
        assert len(rows) == expected["direct"]
        assert meta["threads"] == 9
        for kind, count in expected.items():
            current = meta[kind]
            assert current["inputs"] == count
            assert len(set(current["ids"])) == len(current["labels"])
            if kind == "binding":
                group = (
                    read(P / (prefix.name + "_binding.csv"))
                    if prefix.parent == P
                    else rows[::4]
                )
                tools += count
            else:
                group = [r for r in rows if r[kind] != ""]
            assert len(group) == count
            assert sum(int(r[kind + "_tokens"]) for r in group) == current["tokens"]
            total += count
            if kind == "direct":
                direct += count
            tokens += current["tokens"]
            seconds += current["seconds"]
            flips += current["flips"]
            worst = max(worst, current["max_repeat"])
    print(
        f"{len(groups)} runs, {direct} direct answers, {tools} binding prompts, {total} total scored prompts, {tokens} unpadded input tokens, {seconds:.1f} summed scoring seconds."
    )
    print(
        f"Repeated first batches: {flips} top-choice changes. Maximum absolute logit difference {worst:g}."
    )


if __name__ == "__main__":
    main()
