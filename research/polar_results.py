from stats import np, pd, P, win, ci


def main():
    rows = []
    for m in ["model", "smol"]:
        d = pd.read_csv(P / f"{m}_polar.csv")
        first = pd.read_csv(P / f"{m}_patch.csv").query("single==1")
        assert set(zip(first.project, first.bug)) == set(zip(d.project, d.bug))
        for framing, g, b in [
            ("correct", d.positiveg, d.positiveb),
            ("incorrect", -d.negativeg, -d.negativeb),
            ("contrast", d.positiveg - d.negativeg, d.positiveb - d.negativeb),
        ]:
            a = g > 0
            v = b > 0
            lo = ci(win(g - b).groupby(d.project).mean())
            rows.append(
                dict(
                    model=m,
                    framing=framing,
                    n=len(d),
                    approve_fixed=a.sum(),
                    approve_bug=v.sum(),
                    separate=(a & ~v).sum(),
                    reverse=(~a & v).sum(),
                    same=(a == v).sum(),
                    ties=(g == b).sum(),
                    rank=win(g - b).mean(),
                    macro=lo[0],
                    lo=lo[1],
                    hi=lo[2],
                )
            )
        print(
            m,
            "same token after polarity inversion",
            sum((d.positiveg > 0) == (d.negativeg > 0))
            + sum((d.positiveb > 0) == (d.negativeb > 0)),
        )
    f = pd.DataFrame(rows)
    print(f.round(3).to_string(index=False))
    f.to_csv(P / "polarity_results.csv", index=False)


if __name__ == "__main__":
    main()
