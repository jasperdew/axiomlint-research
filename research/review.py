from stats import np, pd, P, win, auc, ci, sign


def budget(a, wrong):
    cap = len(a) // 4
    thr = np.sort(a)[-cap]
    w = (a > thr) * 1.0 + (a == thr) * (cap - sum(a > thr)) / sum(a == thr)
    return (w * wrong).sum()


def main():
    d = {m: pd.read_csv(P / f"{m}_patch.csv") for m in ["model", "smol"]}
    assert d["model"][["project", "bug", "single", "delta"]].equals(
        d["smol"][["project", "bug", "single", "delta"]]
    )
    records = []
    subs = []
    for m, x in d.items():
        c = x.complete > 0
        print(
            m,
            "fixed picked",
            sum(c),
            "ties",
            sum(x.complete == 0),
            "counts",
            len(x),
            x.project.nunique(),
        )
        for name, g in [
            ("overall", x),
            ("single", x[x.single == 1]),
            ("same_chars", x[x.delta == 0]),
            ("same_tokens", x[x.same_tokens == 1]),
            ("shorter", x[x.delta < 0]),
            ("longer", x[x.delta > 0]),
        ]:
            dec = (g.fixed > 0).astype(int) - (g.buggy > 0).astype(int)
            diff = win(g.fixed - g.buggy)
            by = diff.groupby(g.project).mean()
            z = dict(
                model=m,
                subset=name,
                n=len(g),
                projects=len(by),
                choose=win(g.complete).mean(),
                approve_fixed=sum(g.fixed > 0),
                approve_bug=sum(g.buggy > 0),
                both_yes=sum((g.fixed > 0) & (g.buggy > 0)),
                both_no=sum((g.fixed <= 0) & (g.buggy <= 0)),
                separate=sum(dec == 1),
                reverse=sum(dec == -1),
                review=diff.mean(),
                review_macro=by.mean(),
                shorter=win(-g.delta).mean(),
                longer=win(g.delta).mean(),
            )
            if name == "overall":
                print(
                    "cluster macro review",
                    ci(by),
                    "sign",
                    sign(by - 0.5),
                    "completion",
                    ci(win(g.complete).groupby(g.project).mean()),
                    "same label ranking",
                    diff[dec == 0].mean(),
                )
                print("projects", g.groupby("project").size().to_dict())
            subs.append(z)
        for k, b in d.items():
            margin = np.where(c, b.fixed, b.buggy)
            for key, a in [
                ("reject", 1.0 * (margin <= 0)),
                ("review_score", -margin),
                ("disagreement", 1.0 * ((b.complete > 0) != c)),
                ("author_uncertainty", -abs(x.complete.to_numpy())),
                ("longer_selected", np.where(c, x.delta, -x.delta)),
                ("shorter_selected", np.where(c, -x.delta, x.delta)),
            ]:
                wrong = ~c
                records.append(
                    dict(
                        author=m,
                        review=k,
                        method=key,
                        errors=wrong.sum(),
                        signals=(
                            sum(a > 0) if key in ["disagreement", "reject"] else None
                        ),
                        hit=(
                            sum((a > 0) & wrong)
                            if key in ["disagreement", "reject"]
                            else None
                        ),
                        false=(
                            sum((a > 0) & c)
                            if key in ["disagreement", "reject"]
                            else None
                        ),
                        auc=auc(wrong, a),
                        found89=budget(a, wrong),
                    )
                )
    f = pd.DataFrame(records)
    s = pd.DataFrame(subs)
    print(s.round(3).to_string(index=False))
    print(f.round(3).to_string(index=False))
    f.to_csv(P / "review_budget.csv", index=False)
    s.to_csv(P / "patch_results.csv", index=False)


if __name__ == "__main__":
    main()
