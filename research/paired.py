from stats import pd, np, P, ci, sign, auc, win


def main():
    results = []
    summ = []
    for m in ["model", "smol"]:
        d = pd.read_csv(P / f"{m}_controls.csv")
        for corpus, x in d.groupby("corpus"):
            rows = []
            for task, g in x.groupby("task"):
                y = g.gold
                r = dict(model=m, corpus=corpus, task=task, n=len(y), positive=y.mean())
                for k, v in [
                    ("spec", g.anonymous),
                    ("input", g.input_only),
                    ("neg", -g.negated),
                    ("contrast", g.anonymous - g.negated),
                    ("residual", g.anonymous - g.input_only),
                ]:
                    r[k] = auc(y, v)
                    r[k + "_accuracy"] = ((v > 0) == y).mean()
                    r[k + "_center"] = ((v > v.mean()) == y).mean()
                    r[k + "_constant"] = int((v > 0).nunique() == 1)
                r["flips"] = ((g.anonymous > 0) != (g.negated > 0)).mean()
                rows.append(r)
                results.append(r)
            f = pd.DataFrame(rows)
            print(m, corpus, len(f), "tasks", len(x), "items")
            for k in ["spec", "input", "neg", "contrast", "residual"]:
                score = ci(f[k])
                ds = ci(f[k] - f.input)
                cent = ci(f[k + "_center"] - f[k + "_accuracy"])
                summ.append(
                    dict(
                        model=m,
                        corpus=corpus,
                        method=k,
                        auc=score[0],
                        lo=score[1],
                        hi=score[2],
                        diff=ds[0],
                        dlo=ds[1],
                        dhi=ds[2],
                        p=sign(f[k] - f.input),
                        acc=f[k + "_accuracy"].mean(),
                        centered=f[k + "_center"].mean(),
                        lift=cent[0],
                        lift_lo=cent[1],
                        lift_hi=cent[2],
                        constant=f[k + "_constant"].sum(),
                    )
                )
            print(
                "flips",
                f.flips.mean(),
                "constant subset",
                f.loc[f.spec_constant == 1, "spec"].mean(),
                "mean positive",
                f.positive.mean(),
                "mean majority",
                np.maximum(f.positive, 1 - f.positive).mean(),
            )
    z = pd.DataFrame(summ)
    print(z.round(3).to_string(index=False))
    z.to_csv(P / "control_results.csv", index=False)
    pd.DataFrame(results).to_csv(P / "control_tasks.csv", index=False)


if __name__ == "__main__":
    main()
