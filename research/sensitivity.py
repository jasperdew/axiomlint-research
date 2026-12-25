"""Resample functions jointly, then stress-test with skewed bundles of tests."""

from stats import np, pd, P, win, auc, ci


def hit(a, y):
    cap = len(y) // 4
    thr = np.partition(a, -cap)[-cap]
    return sum(y[a > thr]) + (cap - sum(a > thr)) * y[a == thr].mean()


def main():
    o = []
    for model in ["model", "smol"]:
        d = pd.read_csv(P / f"{model}_controls.csv")
        for corpus, g in d.groupby("corpus"):
            g = g.sort_values(["task", "item"]).reset_index(drop=True)
            s = g.anonymous.to_numpy()
            y = (s > 0) != g.gold.to_numpy()

            def center(v):
                return (v - v.groupby(g.task).transform("mean")).to_numpy()

            scores = np.stack(
                [
                    center(g.anonymous) * (1 - 2 * (s > 0)),
                    -abs(s),
                    center(g.input_only) * (1 - 2 * (s > 0)),
                ]
            )
            groups = list(g.groupby("task").indices.values())
            rng = np.random.default_rng(10881)
            rows = []
            for _ in range(3000):
                ix = np.concatenate(
                    [groups[j] for j in rng.integers(len(groups), size=len(groups))]
                )
                rows.append([hit(a[ix], y[ix]) / (len(ix) // 4) for a in scores])
            arr = np.array(rows)
            for j, k in [(1, "low_margin"), (2, "null_center")]:
                diff = arr[:, 0] - arr[:, j]
                o.append(
                    dict(
                        model=model,
                        corpus=corpus,
                        comparison=k,
                        observed=(hit(scores[0], y) - hit(scores[j], y))
                        / (len(y) // 4),
                        lo=np.quantile(diff, 0.025),
                        hi=np.quantile(diff, 0.975),
                    )
                )
            if corpus == "he":
                from itertools import combinations

                bundle = []
                for ind in groups:
                    local = []
                    for idx in combinations(ind, 3):
                        a = s[list(idx)]
                        b = g.gold.to_numpy()[list(idx)]
                        local.append(
                            dict(
                                mixed=(0 < b.sum() < 3),
                                direct=((a > 0) == b).mean(),
                                centered=((a > a.mean()) == b).mean(),
                            )
                        )
                    t = pd.DataFrame(local).groupby("mixed").mean().reset_index()
                    bundle.append(t)
                c = pd.concat(bundle)
                print(
                    model,
                    "HumanEval all unique triplets, equal weight within task and stratum",
                    c.groupby("mixed").agg(
                        {"direct": ["size", "mean"], "centered": "mean"}
                    ),
                )
    out = pd.DataFrame(o)
    out.to_csv(P / "budget_sensitivity.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
