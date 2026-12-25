"""Generate manuscript rows and a forest plot directly from archived estimates."""

from pathlib import Path

import numpy as np

from attribution.panel import MODELS
from attribution.verify import read

NAMES = {"llama": "Llama", "gemma": "Gemma", "q15": "Qwen"}
OUT = Path("paper/tables")


def row(*values):
    return " & ".join(map(str, values)) + r" \\"


def fmt(x):
    return f"{x:.3f}" if np.isfinite(x) else "--"


def interval(r, scale=1):
    if scale == 1:
        return f"{r['mean']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"
    return f"{r['mean'] * 100:+.1f} [{r.lo * 100:+.1f}, {r.hi * 100:+.1f}]"


def save(name, lines):
    (OUT / f"att_{name}.tex").write_text("\n".join(lines) + "\n")


def plot(stats):
    lines = [r"\setlength{\unitlength}{1pt}\begin{picture}(418,129)"]

    def pos(t):
        return round(98 + 1000 * (t - 0.4), 4)

    for v in range(4, 8):
        x = pos(v / 10)
        lines.append(rf"\put({x},19){{\color{{light}}\line(0,1){{108}}}}")
        lines.append(rf"\put({x},5){{\makebox(0,8){{\scriptsize {v / 10:.1f}}}}}")
    lines.append(rf"\put({pos(0.5)},19){{\color{{ink}}\line(0,1){{108}}}}")
    for j, key in enumerate(MODELS):
        for i, label in enumerate(["all_full", "same_full"]):
            s = stats.loc[("program", key, label)]
            y = 119 - 37 * j - i * 15
            name = NAMES[key] + (" / all" if not i else " / same")
            color = "teal" if not i else "rust"
            lines.append(
                rf"\put(0,{y - 3}){{\makebox(91,7)[r]{{\footnotesize {name}}}}}"
            )
            lines.append(
                rf"\put({pos(s.lo):.2f},{y}){{\color{{{color}}}\line(1,0){{{1000 * (s.hi - s.lo):.2f}}}}}"
            )
            lines.append(
                rf"\put({pos(s['mean']):.2f},{y}){{\color{{{color}}}\circle*{{5}}}}"
            )
    save("plot", lines + [r"\end{picture}"])


def main():
    summary = read("summary").set_index(["source", "model", "metric"]).sort_index()
    quality = (
        read("quality").set_index(["source", "model", "subset", "method"]).sort_index()
    )
    stress = read("stress").set_index(["source", "model"]).sort_index()
    costs = read("cost").set_index(["source", "model", "metric"]).sort_index()
    lines = {
        k: []
        for k in [
            "forecast",
            "identify",
            "ranking",
            "cost",
            "gain",
            "audit",
            "transfer",
        ]
    }
    for panel in ["program", "schema"]:
        for model in MODELS:
            name = NAMES[model]
            stat = summary.loc[(panel, model), :]
            qual = quality.loc[(panel, model), :]
            available = (panel, model) in stress.index
            if available:
                cost = costs.loc[(panel, model), :]
                s = stress.loc[panel, model]
            if panel == "program":

                def value(k, stat=stat):
                    return stat.loc[k, "mean"]

                q = qual.loc["ambiguous"]
                f = q.loc["full"]
                lines["forecast"].append(
                    row(
                        name,
                        int(f["count"]),
                        int(f.positives),
                        int(f.blocks),
                        *[
                            fmt(q.loc[k, "brier"])
                            for k in ["full", "uniform", "sign", "absolute"]
                        ],
                        fmt(f.auc),
                    )
                )
                if available:
                    lines["identify"].append(
                        row(
                            name,
                            int(s["count"]),
                            int(f["count"]),
                            round(s["count"] * value("ambiguous_given_precisions")),
                            round(s["count"] * cost.loc["unresolved", "mean"]),
                            int(s.examples),
                        )
                    )
                else:
                    assert value("win") == 0
                    lines["identify"].append(row(name, 0, "--", "--", "--", "--"))
                for label in ["all", "same"]:
                    lines["ranking"].append(
                        row(
                            name,
                            label,
                            int(stat.loc[label + "_full", "count"]),
                            *[
                                fmt(value(label + "_" + k))
                                if label + "_" + k in stat.index
                                else "--"
                                for k in ["full", "raw", "sign", "hidden", "peer"]
                            ],
                        )
                    )
                lines["gain"].append(
                    row(
                        name,
                        *[
                            interval(stat.loc[k], 100)
                            for k in ["gain", "allocation", "within"]
                        ],
                    )
                )
                if available:
                    lines["cost"].append(
                        row(
                            name,
                            *[
                                f"{cost.loc[k, 'mean']:.2f}"
                                for k in [
                                    "initial",
                                    "first",
                                    "random",
                                    "adaptive",
                                    "oracle",
                                    "total",
                                ]
                            ],
                            interval(cost.loc["vs_random"]),
                        )
                    )
                lines["audit"].append(
                    row(
                        name,
                        *[
                            f"{100 * value(k):.1f}"
                            for k in [
                                "gate",
                                "signed",
                                "local",
                                "raw",
                                "direct",
                                "quota",
                            ]
                        ],
                        fmt(qual.loc[("loss", "full"), "auc"]),
                        fmt(qual.loc[("joint", "full"), "auc"]),
                    )
                )
            else:
                lines["transfer"].append(
                    row(
                        name,
                        int(s["count"]),
                        int(s.examples),
                        *[
                            f"{100 * stat.loc[k, 'mean']:+.1f}"
                            for k in ["gain", "allocation", "within"]
                        ],
                        fmt(stat.loc["all_full", "mean"]),
                        fmt(stat.loc["same_full", "mean"]),
                        f"{cost.loc['total', 'mean']:.2f}",
                    )
                )
    for name, rows in lines.items():
        save(name, rows)
    polarity = read("polarity_summary").set_index("metric")
    rows = []
    for mapping in ["normal", "inverse"]:
        for order in ["first", "last"]:
            suffix = mapping + "_" + order
            rows.append(
                row(
                    "Ordinary" if mapping == "normal" else "Inverted",
                    order,
                    round(768 * polarity.loc["true_" + suffix, "mean"]),
                    f"{100 * polarity.loc['accuracy_' + suffix, 'mean']:.1f}",
                    fmt(polarity.loc["rank_" + suffix, "mean"]),
                )
            )
    save("polarity", rows)
    plot(summary)


if __name__ == "__main__":
    main()
