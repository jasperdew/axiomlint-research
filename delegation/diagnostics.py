"""Prespecified operator position, hypothetical repairs and failures."""

import numpy as np
import pandas as pd

from delegation.evaluate import read
from delegation.tasks import AUTHORS, P


def crossing(real, ideal, target=0.01):
    """Closed interval of independent repair probabilities reaching the edge."""
    if min(real, ideal) >= target:
        return 0.0, 1.0
    if max(real, ideal) < target:
        return np.nan, np.nan
    point = (target - real) / (ideal - real)
    return (point, 1.0) if ideal > real else (0.0, point)


def main():
    rows = []
    d = read("decision")
    items = read("items")
    for model in AUTHORS:
        r = d[d.model == model].iloc[0]
        s = items[items.model == model]
        bind = read(model + "_binding")
        miss = s.op != s.chosen_op
        lo, hi = crossing(r.tool_edge, r.ideal_edge)
        rows.append(
            dict(
                model=model,
                **{letter: sum(bind.choice == j) for j, letter in enumerate("ABCD")},
                correct_bindings=int(r.correct_binding),
                mismatched_calls=int(miss.sum()),
                correct_despite_mismatch=int(((s.tool == s.gold) & miss).sum()),
                direct_true=int((s.direct > 0).sum()),
                request_yes=int((s.request > 0).sum()),
                broken_on_any_tool=int(
                    ((s.tool != s.gold) & ((s.direct > 0) == s.gold)).sum()
                ),
                repair_low=lo,
                repair_high=hi,
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(P / "diagnostics.csv", index=False, float_format="%.12g")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
