"""Paired changes on the one-line-only subset after both initial verdicts collapsed."""

from patches import *


def main(path, label, archive):
    e = Engine(path)
    rows = []
    work = []
    for row, g, b, pre, post in sample(Path(archive)):
        if not row["single"]:
            continue
        for v, cand in [("g", g), ("b", b)]:
            for k, adjective in [("positive", "correct"), ("negative", "incorrect")]:
                q = (
                    "Before:\n"
                    + pre
                    + "\nTarget:\n"
                    + cand
                    + "\nAfter:\n"
                    + post
                    + "\nIs the target line "
                    + adjective
                    + " in this Java fragment? Reply Yes or No."
                )
                work.append((row, k + v, e.chat(q, "")))
        rows.append(row)
    work.sort(key=lambda t: len(t[2]))
    for i in range(0, len(work), 16):
        t = work[i : i + 16]
        scores, _ = e.forward([a[2] for a in t], ["Yes", "No"])
        for (r, key, _), (a, b) in zip(t, scores):
            r[key] = float(a - b)
    pd.DataFrame(rows).to_csv(P / (label + "_polar.csv"), index=False)
    print(label, len(rows), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
