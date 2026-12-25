"""Audit complementary Boolean predictions with no gold labels or dependencies."""

import argparse
import csv
import sys
from collections import defaultdict
from fractions import Fraction

from followup.queue_cli import plan


def alerts(rows):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)
    if not tasks:
        raise ValueError("No pairs supplied")
    for task, group in tasks.items():

        def review(key, task=task, group=group):
            entries = [{"id": r["id"], "task": task, "score": r[key]} for r in group]
            return {r["id"]: r for r in plan(entries, 1, seed=0)[0]}

        a, b = review("score"), review("opposite")
        conflicts = [i for i in a if a[i]["prediction"] == b[i]["prediction"]]
        floor = sum(
            (1 - max(a[i]["signed_weight"], b[i]["signed_weight"]) for i in conflicts),
            Fraction(0),
        )
        yield {
            "task": task,
            "inputs": len(group),
            "conflicts": len(conflicts),
            "lower_expected_errors": str(floor),
            "status": "residual guaranteed in expectation"
            if floor > 0
            else "inconclusive",
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="id,task,score,opposite. Exact complements only.")
    args = parser.parse_args()
    with open(args.csv) as stream:
        result = list(alerts(csv.DictReader(stream)))
    writer = csv.DictWriter(sys.stdout, fieldnames=result[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
