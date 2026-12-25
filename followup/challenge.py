"""Exploratory A4 transport and a stricter operational failure label."""

import pandas as pd
from followup.analysis import P, MODELS, data, features, task_rows, error, fit
from followup.diagnostics import auc_ci


def suites(x):
    f = features(x[["base", "task"]])
    t = task_rows(x, f)
    available = error(x).groupby(x.task).sum()
    t["missed"] = (t.task.map(available) - t.top > 1e-8).astype(int)
    return t


def main():
    out = []
    cols = ["n", "consensus", "dispersion", "instability", "margin", "gap"]
    for model in MODELS:
        tr = suites(data("dev", model))
        q = suites(data("validation", model))
        q["poor"] = q.missed
        q["learned"] = fit(tr[cols], tr.missed).predict_proba(q[cols])[:, 1]
        q["low_margin"] = -q.margin
        for signal in ["dispersion", "learned", "low_margin", "n"]:
            out.append(
                dict(
                    model=model,
                    panel="validation",
                    target="residual",
                    signal=signal,
                    tasks=len(q),
                    events=q.poor.sum(),
                    **auc_ci(q, signal),
                )
            )
    for model in ["model", "smol"]:
        a = pd.read_csv(P.parent / "research" / f"{model}_controls.csv")
        for corpus, g in a.groupby("corpus"):
            x = g.rename(columns={"anonymous": "base"}).copy()
            x["project"] = x.task
            # no equivalent wording in this table. The flip feature is not evaluated here.
            x["reword"] = x.base
            t = suites(x)
            for target in ["poor", "missed"]:
                q = t.copy()
                q["poor"] = q[target]
                out.append(
                    dict(
                        model=model,
                        panel=corpus,
                        target=target,
                        signal="dispersion",
                        tasks=len(q),
                        events=q.poor.sum(),
                        **auc_ci(q, "dispersion"),
                    )
                )
    table = pd.DataFrame(out)
    print(table.round(3).to_string(index=False))
    table.to_csv(P / "challenge.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
