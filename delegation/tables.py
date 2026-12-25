"""Generate report evidence directly from the archived CSVs."""

import csv
from pathlib import Path

from delegation.tasks import AUTHORS, P

OUT = Path("paper/tables")
NAMES = {"llama": "Llama", "gemma": "Gemma", "q15": "Qwen"}


def load(name):
    with (P / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def row(*args):
    return " & ".join(map(str, args)) + " " + chr(92) * 2


def save(name, lines):
    (OUT / ("route_" + name + ".tex")).write_text("\n".join(lines) + "\n")


def pct(v, sign=False):
    return format(100 * float(v), "+.2f" if sign else ".2f")


def interval(r, key="mean"):
    return f"{pct(r[key], True)} [{pct(r['lo'], True)}, {pct(r['hi'], True)}]"


def number(value):
    return format(float(value), ".2f").rstrip("0").rstrip(".")


def screen():
    save(
        "screen",
        [
            row(
                NAMES[r["model"]],
                *[pct(r[k]) for k in ("direct", "random", "margin")],
                interval(r, "vs_random"),
                pct(r["vs_best"], True),
            )
            for r in load("screen")
            if r["source"] == "equal"
        ],
    )


def main():
    screen()
    results = {(r["model"], r["arm"], r["policy"]): r for r in load("policies")}
    contrasts = {(r["model"], r["contrast"]): r for r in load("contrasts")}
    labels = [
        ("direct", "none", "Direct"),
        ("review", "margin", "Review one"),
        ("review", "always", "Review all"),
        ("ideal", "random", "Bound / random"),
        ("ideal", "margin", "Bound / margin"),
        ("tool", "random", "Model / random"),
        ("tool", "margin", "Model / margin"),
        ("tool", "explicit", "Model / ask one"),
        ("tool", "requested", "Model / all Yes"),
        ("tool", "always", "Model / all"),
    ]
    policies = []
    for arm, k, label in labels:
        cells = []
        for m in AUTHORS:
            r = results[m, arm, k]
            cells.extend([pct(r["accuracy"]), number(r["fixed"]), number(r["broken"])])
        policies.append(row(label, *cells))
    save("policies", policies)
    save(
        "contrasts",
        [
            row(title, *[interval(contrasts[m, k]) for m in AUTHORS])
            for k, title in [
                ("ideal_vs_random", "Correct binding vs random"),
                ("tool_vs_random", "Model binding vs random"),
                ("targeting_lost_to_tool_errors", "Difference of the edges"),
                ("tool_vs_direct", "Model binding vs direct"),
                ("tool_vs_review", "Model binding vs review"),
                ("explicit_vs_random", "Explicit request vs random"),
            ]
        ],
    )
    save(
        "resource",
        [
            row(
                label,
                *[
                    number(results[m, a, k][field])
                    for m in AUTHORS
                    for field in ("calls", "extra_prompts", "extra_tokens")
                ],
            )
            for a, k, label in labels
            if (a, k)
            in (
                ("review", "margin"),
                ("tool", "margin"),
                ("tool", "explicit"),
                ("tool", "requested"),
                ("tool", "always"),
            )
        ],
    )
    save(
        "binding",
        [
            row(
                NAMES[r["model"]],
                *[
                    r[x]
                    for x in [
                        "A",
                        "B",
                        "C",
                        "D",
                        "correct_bindings",
                        "mismatched_calls",
                        "correct_despite_mismatch",
                    ]
                ],
            )
            for r in load("diagnostics")
        ],
    )


if __name__ == "__main__":
    main()
