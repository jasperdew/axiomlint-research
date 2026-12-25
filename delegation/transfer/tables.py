"""Generate manuscript tables for the complete transfer design."""

from statistics import mean

from delegation.tables import interval, number, pct, row, save
from delegation.transfer.evaluate import read
from delegation.transfer.tasks import KEYS, PANELS, P

NAMES = ("Llama 3B", "Qwen 1.5B", "Qwen 0.5B")


def main():
    contrasts = {(r["model"], r["contrast"]): r for r in read(P / "contrasts_2.csv")}
    policies = {(r["model"], r["policy"]): r for r in read(P / "policies_2.csv")}
    panels = {(r["model"], r["domain"]): r for r in read(P / "panels_2.csv")}
    save(
        "transfer",
        [
            row(
                name,
                *(
                    pct(policies[k, c]["accuracy"])
                    for c in ("direct", "review", "random", "margin", "all")
                ),
                *(number(policies[k, "margin"][s]) for s in ("fixes", "breaks")),
            )
            for k, name in zip(KEYS, NAMES)
        ],
    )
    save(
        "transfer_gaps",
        [
            row(label, *(interval(contrasts[k, c], "edge") for k in KEYS))
            for label, c in [
                ("Uniform", "random"),
                ("First", "first"),
                ("Longest", "long"),
                ("Shortest", "short"),
                ("Call-only", "ridge"),
                ("Review", "review"),
                ("Direct", "direct"),
            ]
        ],
    )
    save(
        "panels",
        [
            row(
                name,
                *(pct(contrasts[k, "random"][s], True) for s in PANELS),
                pct(contrasts[k, "ideal_random"]["edge"], True),
                pct(contrasts[k, "tool_error_targeting"]["edge"], True),
                pct(contrasts[k, "failure_random"]["edge"], True),
            )
            for k, name in zip(KEYS, NAMES)
        ],
    )
    save(
        "reverse",
        [
            row(
                name,
                *(
                    pct(
                        mean(float(panels[k, d][s]) for d in PANELS),
                        s in ("paired_original", "reversed_edge"),
                    )
                    for s in (
                        "paired_original",
                        "reversed_edge",
                        "answer_flips",
                        "route_changes",
                    )
                ),
            )
            for k, name in zip(KEYS, NAMES)
        ],
    )
    save(
        "transfer_cost",
        [
            row(
                name,
                number(policies[k, "margin"]["prompts"]),
                number(policies[k, "margin"]["tokens"]),
                number(policies[k, "review"]["tokens"]),
                *(pct(panels[k, d]["binding"]) for d in PANELS),
            )
            for k, name in zip(KEYS, NAMES)
        ],
    )


if __name__ == "__main__":
    main()
