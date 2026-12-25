"""Rank retained scores for a single project. No labels or inference required."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import random
import sys


def plan(rows, k, method="signed", audit=0, seed=None):
    if not 1 <= k <= len(rows) or not 0 <= audit <= len(rows) - k:
        raise ValueError("Check review and additional audit sizes")
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate ID")
    groups = defaultdict(list)
    scores = []
    for r in rows:
        if not r["id"] or not r["task"]:
            raise ValueError("Empty ID or task")
        s = Fraction(str(r["score"]))
        groups[r["task"]].append(s)
        scores.append(s)
    derived = []
    for r, s in zip(rows, scores):
        g = groups[r["task"]]
        sign = 1 if s > 0 else -1
        raw = -abs(s)
        local = raw + sum(map(abs, g)) / len(g) if len(g) > 1 else raw
        signed = raw + sign * sum(g) / len(g) if len(g) > 1 else raw
        derived.append(
            dict(
                id=r["id"],
                task=r["task"],
                prediction=s > 0,
                raw=raw,
                local=local,
                signed=signed,
            )
        )
    for rule in ("signed", "local"):
        cutoff = sorted((r[rule] for r in derived), reverse=True)[k - 1]
        share = Fraction(
            k - sum(r[rule] > cutoff for r in derived),
            sum(r[rule] == cutoff for r in derived),
        )
        for r in derived:
            r[rule + "_weight"] = (
                share if r[rule] == cutoff else Fraction(int(r[rule] > cutoff))
            )
    ceiling = sum(abs(r["signed_weight"] - r["local_weight"]) for r in derived) / (
        2 * k
    )
    # Independent random tie-breaking, then sample only from the untouched remainder.
    rng = random.Random(seed)
    rng.shuffle(derived)
    derived.sort(key=lambda r: r[method], reverse=True)
    sampled = set(rng.sample(range(k, len(rows)), audit))
    for i, r in enumerate(derived):
        r["action"] = "review" if i < k else "audit" if i in sampled else "unchecked"
    return derived, ceiling


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", help="One package with id,task,score (True minus False logit)"
    )
    parser.add_argument("-k", type=int, required=True)
    parser.add_argument(
        "--method", choices=["raw", "local", "signed"], default="signed"
    )
    parser.add_argument("--audit", type=int, default=0)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    with open(args.csv) as f:
        rows, bound = plan(
            list(csv.DictReader(f)), args.k, args.method, args.audit, args.seed
        )
    print(
        f"Absolute signed vs local precision difference cannot exceed {float(bound):.2%}.",
        file=sys.stderr,
    )
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    for r in rows:
        out.writerow(
            {k: float(v) if isinstance(v, Fraction) else v for k, v in r.items()}
        )
