"""Generate the manuscript interval plot from paired contrasts without refitting."""

from pathlib import Path

from delegation.tasks import P
from delegation.transfer.evaluate import read


def main():
    out = []

    def put(x, y, label):
        out.append(f"\\put({x:.2f},{y:.2f}){{{label}}}")

    def line(x, y, width, height, color):
        put(x, y, rf"{{\color{{{color}}}\rule{{{width:.2f}pt}}{{{height:.2f}pt}}}}")

    def pos(v):
        return 156 + v * 19

    for v in range(-4, 13, 2):
        x = pos(v)
        line(x, 14, 0.9 if v == 0 else 0.35, 257, "ink" if v == 0 else "light")
        put(
            x,
            0,
            rf"\makebox(0,8){{\scriptsize {v:+d}}}"
            if v
            else r"\makebox(0,8){\scriptsize 0}",
        )
    controls = [
        ("Sequence pilot", "", "tool_vs_random"),
        ("Three panels", "transfer", "random"),
        ("Versions", "releases", "uniform"),
        ("Upload dates", "history", "uniform"),
        ("Versions", "releases", "opposite"),
        ("Upload dates", "history", "opposite"),
        ("Upload dates", "history", "peer"),
    ]
    headings = {
        0: "Against a uniform check",
        4: "Against the opposite rule",
        6: "Against the other author",
    }
    y = 282
    for j, (label, folder, control) in enumerate(controls):
        if j in headings:
            put(0, y, rf"\small\bfseries\color{{ink}} {headings[j]}")
            y -= 21
        values = read(
            P
            / folder
            / ("contrasts_2.csv" if folder == "transfer" else "contrasts.csv")
        )
        put(0, y - 3, rf"\scriptsize {label}")
        for i, k in enumerate(("llama", "q15")):
            r = next(r for r in values if r["model"] == k and r["contrast"] == control)
            lo, mid, hi = (
                pos(float(r[field]) * 100)
                for field in ("lo", "edge" if folder else "mean", "hi")
            )
            level = y + 4 - i * 8
            color = "teal" if i == 0 else "rust"
            line(lo, level - 0.55, hi - lo, 1.1, color)
            for x in (lo, hi):
                line(x, level - 2, 0.65, 4, color)
            line(mid - 2.3, level - 2.3, 4.6, 4.6, color)
        y -= 29 if j not in (3, 5) else 26
    Path("paper/tables/route_figure.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
