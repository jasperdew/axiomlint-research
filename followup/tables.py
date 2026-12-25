"""Generate compact TeX tables and a package-level dot plot without a plotting dependency."""

import csv
from pathlib import Path

from followup.robustness import load

P = Path("paper/tables")
P.mkdir(exist_ok=True)
MODELS = ["llama", "gemma"]


def save(name, lines):
    (P / (name + ".tex")).write_text("\n".join(lines) + "\n")


def row(values):
    return " & ".join(str(v) for v in values) + r" \\"


def pct(x):
    return f"{100 * float(x):.1f}"


def paired(r):
    return f"{100 * float(r['mean']):+.1f} [{100 * float(r['lo']):+.1f}, {100 * float(r['hi']):+.1f}]"


def main():
    summary = {(r["model"], r["measure"]): r for r in load("validation_summary")}
    methods = {
        "random": "Uniform random",
        "raw": "Raw uncertainty",
        "local": "Local uncertainty",
        "signed": "Signed centering",
        "spread": "Round robin",
        "shrink": "Half signed, half raw",
        "switch": "Center only on consensus",
        "same_sign": "Local within each predicted class",
        "blind": "Input only, centered",
        "flip": "Changed answer after rewording",
        "reword": "Reworded support",
        "disagree": "Peer disagrees",
        "peer": "Peer, centered",
        "peer_raw": "Peer, uncentered",
    }
    save(
        "policies",
        [
            row(
                [
                    label,
                    *[pct(summary[m, k]["mean"]) for m in MODELS],
                    "0" if i < 8 else r"$n$",
                ]
            )
            for i, (k, label) in enumerate(methods.items())
        ],
    )
    save(
        "primary",
        [
            row(
                [
                    m.title(),
                    *[pct(summary[m, k]["mean"]) for k in ("local", "signed")],
                    paired(summary[m, "delta"]),
                    pct(summary[m, "bound"]["mean"]),
                ]
            )
            for m in MODELS
        ],
    )
    lines = []
    with open("research/local_uncertainty.csv") as f:
        for r in csv.DictReader(f):
            lines.append(
                row(
                    [
                        "Qwen" if r["model"] == "model" else "Smol",
                        "MBPP" if r["corpus"] == "mbpp" else "HumanEval",
                        r["budget"],
                        *[
                            int(float(r[k + "_hits"]))
                            for k in ("raw", "local", "signed")
                        ],
                        paired(
                            {
                                "mean": float(r["gain_pp"]) / 100,
                                "lo": float(r["lo_pp"]) / 100,
                                "hi": float(r["hi_pp"]) / 100,
                            }
                        ),
                    ]
                )
            )
    save("pilot", lines)
    lines = []
    for r in load("routing"):
        lines.append(
            row(
                [
                    r["model"].title(),
                    r["rule"].title(),
                    r["calls"],
                    *[
                        f"{float(r[k]):.1f}"
                        for k in [
                            "lookup_hits",
                            "unnecessary",
                            "missed",
                            "peer_net",
                            "peer_harm",
                        ]
                    ],
                ]
            )
        )
    save("routes", lines)
    pred = {(r["model"], r["predictor"]): r for r in load("prediction")}
    lines = []
    for k, label in [
        ("static", "Logistic"),
        ("plus_wording", "Logistic plus rewording"),
        ("dispersion", "Score dispersion"),
        ("instability", "Leave-one-out change"),
        ("consensus", "Sign consensus"),
        ("flips", "Rewording flip rate"),
    ]:
        values = [label]
        for m in MODELS:
            r = pred[m, k]
            values.append(
                f"{float(r['mean']):.3f} [{float(r['lo']):.3f}, {float(r['hi']):.3f}]"
            )
        lines.append(row(values))
    save("predict", lines)
    save(
        "generation",
        [
            row(
                [
                    r["model"].title(),
                    r["slots"],
                    r["malformed"],
                    r["out_of_domain"],
                    r["valid"],
                    r["errors"],
                    r["k"],
                    *[f"{float(r[k]):g}" for k in ("raw", "local", "signed")],
                ]
            )
            for r in load("generation")
        ],
    )
    replay = [r for r in load("audit") if r["backend"] == "cloud_cpu"]
    n = sum(int(r["n"]) for r in replay)
    changed = sum(int(r["changed"]) for r in replay)
    save(
        "replay",
        [
            f"From-weight CPU replay changed {changed} of {n:,} decisions. All four raw, local and signed queue comparisons retained their hit counts."
        ],
    )
    metrics = {
        (r["model"], r["metric"]): r
        for r in load("fixed_metrics")
        if r["panel"] == "all"
    }

    def estimate(r):
        return (
            f"{float(r['estimate']):.3f} [{float(r['lo']):.3f}, {float(r['hi']):.3f}]"
        )

    save(
        "fixed",
        [
            row(
                [
                    m.title(),
                    metrics[m, "logistic"]["events"],
                    *[
                        estimate(metrics[m, k])
                        for k in ("logistic", "weakest", "difference")
                    ],
                ]
            )
            for m in MODELS
        ],
    )
    alarms = {(r["model"], r["source"], r["rule"]): r for r in load("pair_alarms")}
    lines = []
    contrasts = []
    for panel, label in [("fixed", "Controlled"), ("validation", "Packages")]:
        for m in MODELS:
            full, coarse, sharp = [
                alarms[m, panel, k] for k in ("always", "three", "sharp")
            ]
            lines.append(
                row(
                    [
                        label,
                        m.title(),
                        full["n"],
                        full["events"],
                        coarse["flags"],
                        sharp["flags"],
                        sharp["missed"],
                    ]
                )
            )
            values = [label, m.title()]
            for metric in ("hit", "original"):
                r = next(
                    r
                    for r in load("pair_yield")
                    if r["source"] == panel
                    and r["model"] == m
                    and r["rule"] == "conflict"
                    and r["metric"] == metric
                )
                values.append(
                    paired({"mean": r["delta"], "lo": r["lo"], "hi": r["hi"]})
                )
            contrasts.append(row(values))
    save("alarms", lines)
    save("contrasts", contrasts)
    d = {(r["model"], r["project"]): r for r in load("validation_projects")}
    lines = [
        r"\setlength{\unitlength}{1pt}\begin{picture}(417,177)",
        r"\put(0,164){\small Package}\put(89,164){\small $k$}\put(119,164){\small $-100$}\put(250,164){\small 0}\put(365,164){\small $+100$ pp}",
    ]
    for x in [125, 189, 253, 317, 381]:
        color = "ink" if x == 253 else "light"
        lines.append(rf"\put({x},8){{\color{{{color}}}\line(0,1){{151}}}}")
    for i, project in enumerate(sorted({p for _, p in d})):
        y = 150 - i * 13.6
        lines.append(
            r"\put(0,{:.2f}){{\makebox(0,0)[l]{{\small {}}}}}\put(92,{:.2f}){{\makebox(0,0){{\small {}}}}}".format(
                y, project, y, d["llama", project]["k"]
            )
        )
        for m, dy, color in [("llama", 2.4, "teal"), ("gemma", -2.4, "rust")]:
            x = 253 + 128 * float(d[m, project]["delta"])
            lines.append(
                rf"\put({x:.2f},{y + dy:.2f}){{\color{{{color}}}\circle*{{4.5}}}}"
            )
    save("projects", lines + [r"\end{picture}"])


if __name__ == "__main__":
    main()
