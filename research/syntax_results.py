from stats import np, pd, P, win, ci, sign


def main():
    rows = []
    for model in ["model", "smol"]:
        d = pd.read_csv(P / f"{model}_syntax.csv")
        for (corpus, task), g in d.groupby(["corpus", "task"]):
            y = g.gold.to_numpy().astype(bool)
            x = g.positive.to_numpy()
            r = g.negative.to_numpy()

            def delta(q):
                return q[y, None] - q[~y]

            p = delta(x)
            q = delta(r)
            a = win(p)
            b = win(-q)
            rows.append(
                dict(
                    model=model,
                    corpus=corpus,
                    task=task,
                    raw=a.mean(),
                    inverted=b.mean(),
                    balanced=(a.mean() + b.mean()) / 2,
                    joint=((p > 0) & (q < 0)).mean(),
                    reversed=(p * q < 0).mean(),
                    ties=((p == 0) | (q == 0)).mean(),
                    both_correct=(((x > 0) == y) & ((r > 0) != y)).mean(),
                )
            )
    t = pd.DataFrame(rows)
    t.to_csv(P / "syntax_tasks.csv", index=False)
    print(t.groupby(["model", "corpus"]).mean().round(3).to_string())
    for (m, k), z in t.groupby(["model", "corpus"]):
        print(m, k, ci(z.balanced), sign(z.balanced - 0.5))


if __name__ == "__main__":
    main()
