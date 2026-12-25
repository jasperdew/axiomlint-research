"""Exploratory paired inversion and injected test-label audit. Equal weight per task."""

from stats import np, pd, P, ci, sign, win


def audit(s, y):
    conf = np.where(y, s, -s)
    # If exactly one expectation is flipped, choose the expectation least supported by this score.
    m = np.broadcast_to(conf, (len(y), len(y))).copy()
    np.fill_diagonal(m, -conf)
    low = m.min(1)
    return np.mean((np.diag(m) == low) / (m == low[:, None]).sum(1))


def main():
    rows = []
    for model in ["model", "smol"]:
        d = pd.read_csv(P / f"{model}_controls.csv")
        for (corpus, task), g in d.groupby(["corpus", "task"]):
            y = g.gold.to_numpy().astype(bool)
            x = g.anonymous.to_numpy()
            r = g.negated.to_numpy()
            u = g.input_only.to_numpy()

            def delta(q):
                return q[y, None] - q[~y]

            p = delta(x)
            q = delta(r)
            a = win(p)
            b = win(-q)
            assert np.allclose((win(delta(u)) + win(-delta(u))) / 2, 0.5)
            v = dict(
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
                random=1 / len(g),
            )
            for name, s in [
                ("specified", x),
                ("centered", x - x.mean()),
                ("no_spec", u - u.mean()),
                ("polarity", x - r),
                ("polarity_centered", (x - r) - (x - r).mean()),
            ]:
                v[name] = audit(s, y)
            rows.append(v)
    t = pd.DataFrame(rows)
    t.to_csv(P / "symmetry_tasks.csv", index=False)
    out = []
    for (m, k), z in t.groupby(["model", "corpus"]):
        print(m, k, "mean", z.mean(numeric_only=True).round(3).to_dict())
        for col in [
            "balanced",
            "joint",
            "both_correct",
            "centered",
            "no_spec",
            "random",
            "specified",
            "polarity_centered",
            "reversed",
        ]:
            lo = ci(z[col])
            out.append(
                dict(model=m, corpus=k, measure=col, mean=lo[0], low=lo[1], high=lo[2])
            )
        print(
            "CI balanced",
            ci(z.balanced),
            "p",
            sign(z.balanced - 0.5),
            "loss",
            ci(z.raw - z.balanced),
            "centered minus input",
            ci(z.centered - z.no_spec),
        )
    pd.DataFrame(out).to_csv(P / "symmetry_results.csv", index=False)


if __name__ == "__main__":
    main()
