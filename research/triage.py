"""Exploratory: localize real errors in the models' own forced Boolean guesses."""

from stats import np, pd, P, win, auc, ci


def main():
    d = {}
    for m in ["model", "smol"]:
        d[m] = (
            pd.read_csv(P / f"{m}_controls.csv")
            .sort_values(["corpus", "task", "item"])
            .reset_index(drop=True)
        )
    assert d["smol"][["corpus", "task", "item", "gold"]].equals(
        d["model"][["corpus", "task", "item", "gold"]]
    )
    allrows = []
    for m, x in d.items():
        for corpus, g in x.groupby("corpus"):
            v = g.anonymous
            y = v.gt(0)
            wrong = y.ne(g.gold)
            other = d["model" if m == "smol" else "smol"].loc[g.index].anonymous
            center = lambda a: a - a.groupby(g.task).transform("mean")
            methods = {
                "random": v * 0,
                "low_margin": -abs(v),
                "other_label": 1.0 * (other.gt(0) != y),
                "other_score": other * (1 - 2 * y),
                "own_center": center(v) * (1 - 2 * y),
                "other_center": center(other) * (1 - 2 * y),
                "null_center": center(g.input_only) * (1 - 2 * y),
                "negation_violation": 1.0 * (g.negated.gt(0) == y),
                "negation_score": g.negated * (2 * y - 1),
            }
            for rule, a in methods.items():
                cap = len(a) // 4

                def detect(s, y, c):
                    th = s.nlargest(c).iloc[-1]
                    weight = (s > th).astype(float) + (s == th) * (
                        c - s.gt(th).sum()
                    ) / s.eq(th).sum()
                    return sum(weight * y)

                hits = detect(a, wrong, cap)
                top1 = np.mean(
                    [
                        detect(a.loc[j], wrong.loc[j], 1)
                        for j in g.groupby("task").groups.values()
                    ]
                )
                allrows.append(
                    dict(
                        author=m,
                        corpus=corpus,
                        rule=rule,
                        n=len(a),
                        wrong=wrong.sum(),
                        cap=cap,
                        found=hits,
                        auc=auc(wrong, a),
                        top1=top1,
                    )
                )
    out = pd.DataFrame(allrows)
    out.to_csv(P / "triage.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
