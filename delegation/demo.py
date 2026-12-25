"""Replay a frozen author and actually execute one selected Python check."""

import argparse
import csv
import json

from delegation.tasks import AUTHORS, SYMBOLS, P, generate, reference, run_tool


def read(key):
    with (P / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def replay(model, task, mode="margin"):
    """Read only one cached binding and four predictions. Access no labels."""
    specs = [r for r in generate() if r["task"] == task]
    if len(specs) != 4:
        raise ValueError("Unknown contract")
    answers = {r["uid"]: r for r in read(model)}
    cases = [answers[t["uid"]] for t in specs]
    binding = next(b for b in read(model + "_binding") if b["task"] == task)
    scores = [
        -abs(float(r["direct"])) if mode == "margin" else float(r["request"])
        for r in cases
    ]
    index = max(range(4), key=scores.__getitem__)
    r = specs[index]
    choice = r["options"][int(binding["choice"])]
    output = run_tool(r["stat"], choice, r["x"], r["t"])
    predictions = [float(item["direct"]) > 0 for item in cases]
    original = predictions[index]
    predictions[index] = output
    return dict(
        model=model,
        task=task,
        rule=r["spec"],
        inputs=[t["x"] for t in specs],
        scores=scores,
        selected_zero_based=index,
        tied=scores.count(scores[index]) > 1,
        original=original,
        operator_selected=SYMBOLS[choice],
        threshold=r["t"],
        executed_answer=output,
        final=predictions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=AUTHORS)
    parser.add_argument("task", help="contract identifier such as s0-o0-k0")
    parser.add_argument("--mode", choices=("margin", "explicit"), default="margin")
    parser.add_argument(
        "--reveal", action="store_true", help="score only after making the decision"
    )
    args = parser.parse_args()
    out = replay(args.model, args.task, args.mode)
    if args.reveal:
        t = [r for r in generate() if r["task"] == args.task][
            out["selected_zero_based"]
        ]
        out["reference"] = reference(t["stat"], t["op"], t["x"], t["t"])
        out["net"] = int(out["executed_answer"] == out["reference"]) - int(
            out["original"] == out["reference"]
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
