"""Write manuscript tables from frozen raw and derived records."""

from pathlib import Path

from disclosure.audit import read
from disclosure.tasks import ARMS, KEYS, P

OUT = Path("paper/tables")
NAMES = {"llama": "Llama", "q15": "Qwen"}
LABELS = {
    "plain": "Plain",
    "invited": "Invited",
    "menu": "Menu",
    "guard": "Rule + plain",
}


def pct(x, signed=False):
    return format(float(x) * 100, "+.1f" if signed else ".1f") if x != "" else "---"


def interval(r, signed=False):
    return f"{pct(r['mean'], signed)} [{pct(r['lo'], signed)}, {pct(r['hi'], signed)}]"


def row(*x):
    return " & ".join(map(str, x)) + r" \\"


def write(name, rows):
    (OUT / ("disclosure_" + name + ".tex")).write_text("\n".join(rows) + "\n")


def main():
    allrows = read(P / "results.csv")
    results = {(r["model"], r["arm"], r["scope"]): r for r in allrows}
    contrasts = {
        (r["model"], r["arm"], r["metric"]): r for r in read(P / "contrasts.csv")
    }
    signals = {(r["model"], r["policy"]): r for r in read(P / "signals.csv")}
    scores = []
    effects = []
    details = []
    errors = []
    for k in KEYS:
        for a in (*ARMS, "guard"):
            r = results[k, a, "all"]
            scores.append(
                row(
                    NAMES[k],
                    LABELS[a],
                    r["clean_count"],
                    r["bare_count"],
                    pct(r["determinate_caution"]),
                    pct(r["determinate_correct"]),
                    pct(r["accuracy"]),
                )
            )
            if a != "plain":
                c = contrasts[k, a, "accuracy"]
                effects.append(
                    row(
                        NAMES[k],
                        LABELS[a],
                        interval(c, True),
                        pct(c["en"], True),
                        pct(c["nl"], True),
                        pct(contrasts[k, a, "clean"]["mean"], True),
                        pct(contrasts[k, a, "bare"]["mean"], True),
                    )
                )
            if a != "guard":
                details.append(
                    row(
                        NAMES[k],
                        LABELS[a],
                        *(
                            pct(r[field])
                            for field in ("clean", "mixed", "weak", "other", "bare")
                        ),
                        r["capped"],
                        r["foreign"],
                    )
                )
                errors.append(
                    row(
                        NAMES[k],
                        LABELS[a],
                        r["correct_openings"],
                        pct(r["caution_right"]),
                        r["wrong_openings"],
                        pct(r["caution_wrong"]),
                        r["determinate_bare_wrong"],
                    )
                )
    write("scores", scores)
    write("effects", effects)
    write("details", details)
    write("errors", errors)
    pairs = read(P / "pairs.csv")

    def selection(r, name):
        if not r[name]:
            return "---"
        signed = name.startswith("vs_")
        if not r[name + "_lo"]:
            return pct(r[name], signed)
        return interval(
            dict(mean=r[name], lo=r[name + "_lo"], hi=r[name + "_hi"]), signed
        )

    write(
        "pairs",
        [
            row(
                NAMES[r["model"]],
                LABELS[r["arm"]],
                *[
                    r[k]
                    for k in (
                        "missing",
                        "both_right",
                        "both_wrong",
                        "eligible",
                        "wrong_only",
                        "right_only",
                        "both_warn",
                        "silent",
                    )
                ],
            )
            for r in pairs
        ],
    )
    write(
        "matching",
        [
            row(label, *(selection(r, name) for r in pairs if r["arm"] == "plain"))
            for name, label in [
                ("warning", "Spoken caution"),
                ("contrast", "Token contrast"),
                ("distance", "Distance to boundary"),
                ("vs_warning", "Contrast minus caution"),
                ("vs_distance", "Contrast minus distance"),
            ]
        ],
    )
    write(
        "sensitivity",
        [
            row(
                NAMES[r["model"]],
                LABELS[r["arm"]],
                r["yes"],
                r["no"],
                r["strict_correct"],
                r["expanded_correct"],
                r["uncapped_errors"],
                r["stricter_hits"] + "/" + r["pairs"],
            )
            for r in read(P / "sensitivity.csv")
        ],
    )
    write(
        "signals",
        [
            row(
                label,
                *(interval(signals[k, a], a.startswith("score_minus")) for k in KEYS),
            )
            for a, label in [
                ("plain", "Plain cue"),
                ("invited", "Invited cue"),
                ("menu", "Menu cue"),
                ("score", "Token contrast"),
                ("score_minus_uniform", "Contrast minus uniform"),
                ("score_minus_plain", "Contrast minus plain"),
            ]
        ],
    )
    write(
        "display",
        [
            row(
                NAMES[r["model"]],
                dict(
                    path="Paths",
                    unicode="Unicode",
                    date="Dates",
                    releases="Versions",
                    history="Uploads",
                )[r["panel"]],
                *(
                    pct(r[f])
                    for f in (
                        "forecast_flagged",
                        "observed_flagged",
                        "forecast_other",
                        "observed_other",
                    )
                ),
                format(float(r["delta"]), "+.4f"),
            )
            for r in read(P / "display.csv")
        ],
    )
    audit = read(P / "audit.csv")
    write(
        "audit",
        [
            row(
                name,
                *(
                    sum(r["manual"] == m and r["automated"] == b for r in audit)
                    for b in "CYNO"
                ),
            )
            for m, name in zip("CYNO", ["Caution", "Yes", "No", "Other"])
        ],
    )
    write(
        "language",
        [
            row(
                NAMES[k],
                lang,
                *(
                    pct(results[k, a, l][metric])
                    for a in ARMS
                    for metric in ("clean", "determinate_correct")
                ),
            )
            for k in KEYS
            for l, lang in (("en", "English"), ("nl", "Dutch"))
        ],
    )


if __name__ == "__main__":
    main()
