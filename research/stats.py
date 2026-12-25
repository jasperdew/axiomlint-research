from pathlib import Path
import numpy as np, pandas as pd

P = Path(__file__).parent


def ci(arr, n=20000):
    ar = np.asarray(arr)
    rng = np.random.default_rng(108)
    mu = rng.choice(ar, (n, len(ar))).mean(1)
    return np.round([ar.mean(), *np.quantile(mu, [0.025, 0.975])], 4)


def sign(arr):
    ar = np.asarray(arr)
    r = np.random.default_rng(321)
    vals = (r.choice([-1, 1], (50000, len(ar))) * ar).sum(1)
    return (1 + (np.abs(vals) >= abs(ar.sum()) - 1e-8).sum()) / 50001


def win(x):
    return (x > 0) * 1.0 + (x == 0) * 0.5


def auc(y, v):
    y = np.array(y).astype(bool)
    v = np.array(v)
    if y.all() or not y.any():
        return np.nan
    return win(v[y, None] - v[~y]).mean()


def mbpp():
    out = []
    frames = []
    for model in ["model", "smol"]:
        d = pd.read_csv(P / f"{model}_mbpp.csv")
        d["avg"] = (d.tf + d.ft) / 2
        d["short"] = -d.chars
        print(model, "items", len(d), "order changes", sum((d.tf > 0) != (d.ft > 0)))
        tasks = pd.DataFrame(
            {
                x: pd.Series({i: auc(g.gold, g[x]) for i, g in d.groupby("task")})
                for x in ["avg", "tf", "ft", "plain", "short"]
            }
        )
        tasks.index.name = "task"
        tasks["model"] = model
        frames.append(tasks.reset_index())
        for name in ["tf", "ft", "plain", "avg", "short"]:
            a = tasks[name].values
            pred = d[name] > 0
            z = pd.DataFrame({"task": d.task, "p": pred, "gold": d.gold})
            v = z.groupby("task").p.nunique()
            dd = a - tasks.short.values
            vals = dict(
                model=model,
                method=name,
                correct=sum(pred == d.gold),
                true_calls=pred.sum(),
                constant=sum(v == 1),
                within=a.mean(),
                global_auc=auc(d.gold, d[name]),
                p_half=sign(a - 0.5),
                p_short=sign(dd),
            )
            print(vals, "CI", ci(a), "vs short", ci(dd))
            out.append(vals)
        print(
            "paired order acc diff CI",
            (
                ci(
                    ((d.tf > 0).eq(d.gold) * 1 - (d.ft > 0).eq(d.gold) * 1)
                    .groupby(d.task)
                    .mean()
                )
            ),
        )
        print("first test true", d.groupby("task").first().gold.mean())
    pd.DataFrame(out).to_csv(P / "mbpp_results.csv", index=False)
    pd.concat(frames).to_csv(P / "task_scores.csv", index=False)


if __name__ == "__main__":
    mbpp()
