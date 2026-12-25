"""Exploratory finite-population audit. One prespecified random sample, no peeking."""

import argparse
from math import comb
from fractions import Fraction


def probability(n, total, m, x):
    return Fraction(comb(total, x) * comb(n - total, m - x), comb(n, m))


def upper(n, m, x, alpha=Fraction(1, 20)):
    """Exact one-sided upper count of errors among the n-m uninspected items."""
    if not 0 <= x <= m <= n or not 0 < alpha < 1:
        raise ValueError("Require 0 <= observed errors <= audit size <= pool size")
    lo, hi = x, n - m + x
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(probability(n, mid, m, j) for j in range(x + 1)) >= alpha:
            lo = mid
        else:
            hi = mid - 1
    return lo - x


def example():
    import pandas as pd
    from followup.analysis import P

    rows = []
    d = pd.read_csv(P / "validation_routes.csv")
    for r in d[d.rule == "random"].itertuples():
        n, m, total = map(int, [r.candidates, r.calls, r.remaining])
        for tolerance in [0.05, 0.20]:
            limit = int(tolerance * (n - m))
            chance = sum(
                probability(n, total, m, j)
                for j in range(m + 1)
                if upper(n, m, j) <= limit
            )
            rows.append(
                dict(
                    model=r.model,
                    project=r.project,
                    pool=n,
                    audit=m,
                    errors=total,
                    tolerance=tolerance,
                    allowable=limit,
                    upper_if_clean=upper(n, m, 0),
                    release_probability=float(chance),
                )
            )
    pd.DataFrame(rows).to_csv(P / "safety.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", action="store_true")
    parser.add_argument("counts", nargs="*", type=int, metavar="N_m_x")
    args = parser.parse_args()
    if args.study:
        example()
    elif len(args.counts) == 3:
        n, m, x = args.counts
        print(f"95% upper count among {n - m} unchecked items = {upper(n, m, x)}")
    else:
        parser.error("Supply pool size, simple random audit size and observed errors")
