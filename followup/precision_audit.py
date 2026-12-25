"""Recompute the original event, fit and comparator under two post hoc perturbations."""

import pandas as pd

from followup.transfer import MODELS, P, analyze


def compare(model):
    a = pd.read_csv(P / f"fixed_{model}.csv")
    b = pd.read_csv(P / f"precision_{model}.csv")
    pd.testing.assert_frame_equal(
        a.drop(columns="base"), b.drop(columns=["repeat", "head32"])
    )
    for col in ["base", "repeat", "head32"]:
        s = a.base if col == "base" else b[col]
        _, rows, _ = analyze(model, a.assign(base=s))
        m = {r["metric"]: r for r in rows if r["panel"] == "all"}
        yield {
            "model": model,
            "readout": col,
            "n": len(s),
            "ties": (s == 0).sum(),
            "changed": ((s > 0) != (a.base > 0)).sum(),
            "max_abs": (s - a.base).abs().max(),
            "events": m["logistic"]["events"],
            "logistic": m["logistic"]["estimate"],
            "weakest": m["weakest"]["estimate"],
            "lo": m["difference"]["lo"],
            "hi": m["difference"]["hi"],
        }


if __name__ == "__main__":
    d = pd.DataFrame([row for model in MODELS for row in compare(model)])
    print(d.round(4).to_string(index=False))
    d.to_csv(P / "precision_audit.csv", index=False, float_format="%.10g")
