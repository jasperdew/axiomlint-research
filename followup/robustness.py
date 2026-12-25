"""Exploratory challenges. Standard-library arithmetic only, package-paired."""

import csv
import itertools
from statistics import mean
from followup.collect import HERE, write


def load(file):
    with (HERE / (file + ".csv")).open() as f:
        return list(csv.DictReader(f))


def auc(rows, col):
    pairs = [
        (float(a[col]), float(b[col]))
        for a in rows
        if a["poor"] == "1"
        for b in rows
        if b["poor"] == "0"
    ]
    return mean((x > y) + 0.5 * (x == y) for x, y in pairs) if pairs else None


def main():
    out = []
    tasks = []
    for model in ["llama", "gemma"]:
        projects = [r for r in load("validation_projects") if r["model"] == model]
        for label, subset in [
            ("all", projects),
            ("without_ubelt", [r for r in projects if r["project"] != "ubelt"]),
            ("multiple_reviews", [r for r in projects if int(r["k"]) >= 2]),
        ]:
            for comparator in ["local", "raw"]:
                d = [float(r["signed"]) - float(r[comparator]) for r in subset]
                active = [x for x in d if abs(x) > 1e-8]
                extremal = sum(
                    abs(sum(v * s for v, s in zip(active, signs))) >= abs(sum(d)) - 1e-8
                    for signs in itertools.product([-1, 1], repeat=len(active))
                )
                k = sum(int(r["k"]) for r in subset)
                out.append(
                    dict(
                        model=model,
                        panel=label,
                        comparator=comparator,
                        n=len(d),
                        nonzero=len(active),
                        macro=mean(d),
                        micro=sum(x * int(r["k"]) for x, r in zip(d, subset)) / k,
                        sign_flip_p=extremal / (2 ** len(active)),
                    )
                )
        group = [r for r in load("validation_tasks") if r["model"] == model]
        for target in ["all", "variable_errors", "all_wrong", "all_right"]:
            use = [
                r
                for r in group
                if target == "all"
                or {
                    "all_wrong": float(r["random"]) == 1,
                    "all_right": float(r["random"]) == 0,
                    "variable_errors": 0 < float(r["random"]) < 1,
                }[target]
            ]
            tasks.append(
                dict(
                    model=model,
                    subset=target,
                    n=len(use),
                    poor=sum(int(r["poor"]) for r in use),
                    **{
                        k: auc(use, k)
                        for k in ["dispersion", "instability", "static", "plus_wording"]
                    },
                )
            )
    write(HERE / "robustness.csv", out)
    write(HERE / "conditional_auc.csv", tasks)


if __name__ == "__main__":
    main()
