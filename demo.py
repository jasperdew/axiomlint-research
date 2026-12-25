"""Rank likely mistakes among Boolean assertions. Standard library only."""

import argparse, csv, math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def prioritize(rows):
    """Return one suspicion score per row. Gold labels never enter the score."""
    groups = defaultdict(list)
    for row in rows:
        s = float(row["anonymous"])
        if not math.isfinite(s):
            raise ValueError("Non-finite model score")
        groups[row["task"]].append(s)
    centers = {k: mean(v) for k, v in groups.items()}
    for row in rows:
        s = float(row["anonymous"])
        yield (centers[row["task"]] - s) * (1 if s > 0 else -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["mbpp", "he"], default="mbpp")
    parser.add_argument(
        "--model",
        choices=["model", "smol"],
        default="model",
        help="model = Qwen, smol = SmolLM2",
    )
    parser.add_argument("--budget", type=int)
    args = parser.parse_args()
    path = Path(__file__).parent / "research" / (args.model + "_controls.csv")
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["corpus"] == args.benchmark]
    budget = len(rows) // 4 if args.budget is None else args.budget
    if not 1 <= budget <= len(rows):
        parser.error(f"budget must be between 1 and {len(rows)}")
    errors = [(float(r["anonymous"]) > 0) != bool(int(r["gold"])) for r in rows]
    print(f"{len(rows)} tests, {sum(errors)} incorrect expectations, {budget} reviews")
    for label, scores in [
        ("Low margin", [-abs(float(r["anonymous"])) for r in rows]),
        ("Within function", list(prioritize(rows))),
    ]:
        cutoff = sorted(scores, reverse=True)[budget - 1]
        share = (budget - sum(s > cutoff for s in scores)) / scores.count(cutoff)
        hits = sum(
            (1 if s > cutoff else share if s == cutoff else 0) * e
            for s, e in zip(scores, errors)
        )
        print(f"{label:<18}{hits:g} errors found, {hits/budget:.1%} review precision")


if __name__ == "__main__":
    main()
