"""Generate manuscript tables, a schedule histogram and an auditable worked case."""

import csv
from collections import Counter
from pathlib import Path

from crossover.contracts import controlled
from crossover.models import MODELS, P

OUT = Path("paper/tables")
NAMES = {
    "llama": "Llama 3B",
    "gemma": "Gemma 1B",
    "little": "Llama 1B",
    "q05": "Qwen 0.5B",
    "q15": "Qwen 1.5B",
}
SLASH = chr(92)


def load(name):
    with (P / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(name, lines):
    (OUT / ("cross_" + name + ".tex")).write_text("\n".join(lines) + "\n")


def row(*values):
    return " & ".join(map(str, values)) + " " + SLASH * 2


def pct(v, sign=False):
    if not v:
        return "--"
    return format(float(v) * 100, "+.1f" if sign else ".1f")


def interval(a, col):
    return f"{pct(a[col], True)} [{pct(a[col + '_lo'], True)}, {pct(a[col + '_hi'], True)}]"


def witness():
    """Find closest matched pair with opposite, strict hits on a lone error."""
    cases = list(controlled())
    x = [float(r["score"]) for r in load("test_llama")]
    z = [float(r["score"]) for r in load("bank_llama")]

    def priorities(v):
        a, b = sum(map(abs, v)) / 4, sum(v) / 4
        return [[a - abs(t) for t in v], [(b - t) * (1 if t > 0 else -1) for t in v]]

    matches = [r for r in load("matches") if r["model"] == "llama"]
    valid = []
    for i in range(0, len(cases), 4):
        b = x[i : i + 4]
        err = [j for j in range(4) if (b[j] > 0) != cases[i + j]["gold"]]
        if len(err) != 1:
            continue
        for match in matches:
            ranks = []
            for key in ["u", "m"]:
                h = int(match[key]) * 4
                for target, other in zip(priorities(b), priorities(z[h : h + 4])):
                    q = target + other
                    if len(set(q)) != 8:
                        break
                    ranks.append(sorted(q, reverse=True).index(target[err[0]]) + 1)
            if [r <= 2 for r in ranks] == [True, False, False, True]:
                valid.append(
                    (
                        float(match["distance"]),
                        i + err[0],
                        ranks,
                        match["u"],
                        match["m"],
                    )
                )
    distance, idx, ranks, u, m = min(valid)
    print(
        "Selected after inspection",
        len(valid),
        cases[idx],
        x[idx],
        ranks,
        distance,
        u,
        m,
    )
    save(
        "example",
        [
            row("Unanimous", ranks[0], "Yes", ranks[1], "No"),
            row("Mixed", ranks[2], "No", ranks[3], "Yes"),
        ],
    )


def histogram():
    # 192 reviews, so each net hit is 100/192 points. Use two-hit bins.
    draws = load("draws")
    lines = [r"\setlength{\unitlength}{1pt}\begin{picture}(420,129)"]
    for panel, (key, color) in enumerate([("llama", "teal"), ("gemma", "rust")]):
        x0 = panel * 215 + 10
        bins = Counter(
            round(float(r["delta"]) * 192) // 2 for r in draws if r["model"] == key
        )
        assert sum(bins.values()) == 2000
        lines.append(rf"\put({x0},113){{\color{{{color}}}\textbf{{{NAMES[key]}}}}}")
        for value in (0, 10, 20, 30):
            y = 23 + 2.5 * value
            lines.append(rf"\put({x0},{y}){{\color{{light}}\line(1,0){{190}}}}")
            lines.append(
                rf"\put({x0 - 2},{y - 3}){{\makebox(0,7)[r]{{\scriptsize {value}}}}}"
            )
        for v, n in bins.items():
            height = n / 8
            assert -5 <= v <= 21 and height <= 88
            lines.append(
                rf"\put({x0 + 7 * (v + 5)},23){{\color{{{color}}}\rule{{6pt}}{{{height:.2f}pt}}}}"
            )
        lines.append(rf"\put({x0 + 35},23){{\color{{ink}}\line(0,1){{85}}}}")
        for hits in [-10, 0, 10, 20, 30, 40]:
            lines.append(
                rf"\put({x0 + 35 + hits * 3.5},10){{\makebox(0,7){{\scriptsize {hits}}}}}"
            )
    save("histogram", lines + [r"\end{picture}"])


def main():
    witness()
    histogram()
    effects = {(r["source"], r["model"]): r for r in load("effects")}
    policies = {(r["source"], r["model"]): r for r in load("policies")}
    a, b, c = [], [], []
    for key in MODELS:
        e = effects["controlled", key]
        p = policies["controlled", key]
        if int(e["pairs"]):
            a.append(
                row(
                    NAMES[key],
                    e["pairs"],
                    e["eligible"],
                    interval(e, "error_shift"),
                    interval(e, "specificity"),
                )
            )
        else:
            a.append(row(NAMES[key], 0, e["eligible"], "Unavailable", "Unavailable"))
        b.append(
            row(
                NAMES[key],
                pct(p["local"]),
                pct(p["signed"]),
                *[
                    pct(p[k], True)
                    for k in ("delta", "allocation", "ranking", "quota_delta")
                ],
            )
        )
        c.append(
            row(
                NAMES[key],
                *[
                    pct(p[k])
                    for k in (
                        "random",
                        "raw",
                        "direct",
                        "gate",
                        "use_signed",
                        "loss_rate",
                    )
                ],
                format(float(p["loss_auc"]), ".3f") if p["loss_auc"] else "--",
            )
        )
    save("primary", a)
    save("pools", b)
    save("gate", c)


if __name__ == "__main__":
    main()
