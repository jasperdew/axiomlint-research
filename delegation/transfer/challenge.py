"""Conditional, second-batch-only stress test. Disabled if pooled transfer fails."""

import json

import numpy as np

from attribution.panel import write
from crossover.design import top
from delegation.tables import interval, row, save
from delegation.transfer.evaluate import read
from delegation.transfer.tasks import KEYS, PANELS, P


def control(sign, pick, lookup):
    counts = sign.sum(1)
    sizes = np.where(sign, counts[:, None], 4 - counts[:, None])
    chosen_true = (pick * sign).sum(1)
    same = np.where(sign, chosen_true[:, None], 1 - chosen_true[:, None]) / sizes
    rare = top(-sizes, 1)
    predictions = np.array(
        [
            [lookup[i // 96, int(m), int(bit)] for bit in bits]
            for i, (m, bits) in enumerate(zip(counts, sign))
        ]
    )
    learned = top(predictions, 1)
    assert np.allclose((same * sign).sum(1), chosen_true)
    assert np.allclose(same.sum(1), 1)
    return same, rare, learned, (pick * (sizes == 1)).sum(1)


def outcome(records):
    direct = np.array([float(r["direct"]) > 0 for r in records]).reshape(-1, 4)
    gold = np.array([int(r["gold"]) for r in records]).reshape(-1, 4)
    tool = np.array([int(r["tool"]) for r in records]).reshape(-1, 4)
    return direct, (tool == gold).astype(float) - (direct == gold).astype(float)


def fit(records):
    book = {}
    for j, d in enumerate(PANELS):
        sign, g = outcome([r for r in records if r["domain"] == d])
        assert len(sign) == 64
        for m in range(5):
            for bit in (0, 1):
                group = g[(sign.sum(1)[:, None] == m) & (sign == bit)]
                book[j, m, bit] = (group.sum() + 8 * g.mean()) / (group.size + 8)
    return book


def main():
    if json.loads((P / "decision_2.json").read_text())["decision"] != "replicate":
        raise SystemExit("Closed by transfer decision. No challenge run.")
    first = read(P / "items_1.csv")
    full = read(P / "items_2.csv")
    seen = set(r["uid"] for r in first)
    rng = np.random.default_rng(61102)
    w = (
        np.hstack([rng.multinomial(96, np.full(96, 1 / 96), 20000) for _ in PANELS])
        / 288
    )
    out = []
    stats = []
    criteria = {}
    for key in KEYS:
        test = [r for r in full if r["model"] == key and r["uid"] not in seen]
        assert [r["domain"] for r in test] == [d for d in PANELS for _ in range(384)]
        train = fit([r for r in first if r["model"] == key])
        sign, g = outcome(test)
        pick = np.array([float(r["pick_margin"]) for r in test]).reshape(-1, 4)
        same, rare, learned, unique = control(sign, pick, train)
        changes = {
            name: ((pick - alt) * g).mean(1)
            for name, alt in [
                ("same", same),
                ("rare", rare),
                ("learned", learned),
                ("uniform", 0.25),
            ]
        }
        changes["between"] = ((same - 0.25) * g).mean(1)
        assert np.allclose(changes["same"] + changes["between"], changes["uniform"])
        for name, diff in changes.items():
            lo, hi = np.quantile(w @ diff, [0.025, 0.975])
            out.append(
                dict(
                    model=key,
                    contrast=name,
                    edge=diff.mean(),
                    lo=lo,
                    hi=hi,
                    **dict(zip(PANELS, diff.reshape(3, 96).mean(1))),
                )
            )
            if key != "q05" and name in ("same", "rare", "learned"):
                criteria[key + "_" + name] = bool(diff.mean() >= 0.01 and lo > 0)
            if key == "q05" and name == "same":
                criteria["small_direction"] = bool(diff.mean() > 0)
        for j, d in enumerate(PANELS):
            ix = slice(j * 96, (j + 1) * 96)
            stats.append(
                dict(
                    model=key,
                    domain=d,
                    suites=96,
                    all_same=int((np.ptp(sign[ix].astype(int), axis=1) == 0).sum()),
                    unique=unique[ix].sum(),
                    uniform_gain=changes["uniform"][ix].mean(),
                    within=changes["same"][ix].mean(),
                    between=changes["between"][ix].mean(),
                )
            )
    write(P / "challenge.csv", out)
    write(P / "challenge_panels.csv", stats)
    comparison = {(r["model"], r["contrast"]): r for r in out}
    save(
        "challenge",
        [
            row(label, *(interval(comparison[k, c], "edge") for k in KEYS))
            for label, c in [
                ("Uniform", "uniform"),
                ("Same answer", "same"),
                ("Between", "between"),
                ("Rare", "rare"),
                ("Learned", "learned"),
            ]
        ],
    )
    result = dict(
        decision="seek_new_data" if all(criteria.values()) else "stop_challenge",
        criteria=criteria,
    )
    (P / "challenge.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
