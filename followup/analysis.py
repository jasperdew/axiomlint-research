"""Offline evaluation. The ranking and feature code accepts no labels."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

P = Path(__file__).parent
MODELS = ["llama", "gemma"]


def weights(a, k):
    a = np.asarray(a, float)
    if not np.isfinite(a).all() or not 1 <= k <= len(a):
        raise ValueError("invalid budget or score")
    t = np.partition(a, -k)[-k]
    return (a > t).astype(float) + (a == t) * ((k - (a > t).sum()) / (a == t).sum())


def features(x):
    s = x.base
    g = x.task
    sign = 2 * (s > 0).astype(int) - 1
    raw = -abs(s)
    n = s.groupby(g).transform("size")
    mu = s.groupby(g).transform("mean")
    signed = (sign * (mu - s)).where(n > 1, raw)
    local = (abs(s).groupby(g).transform("mean") + raw).where(n > 1, raw)
    consensus = abs(sign.groupby(g).transform("mean"))

    # Largest absolute change of signed score when deleting one OTHER observation.
    def instability(v):
        a = v.to_numpy()
        if len(a) <= 2:
            return np.zeros(len(a))
        d = np.abs(a - a.mean())
        top = d.argmax()
        result = np.full(len(a), d[top])
        result[top] = np.delete(d, top).max()
        return result / (len(a) - 1)

    return pd.DataFrame(
        dict(
            raw=raw,
            local=local,
            signed=signed,
            consensus=consensus,
            dispersion=s.groupby(g).transform("std", ddof=0),
            instability=s.groupby(g).transform(instability),
            n=n,
            positive=(s > 0).astype(int),
        )
    )


def policies(x, f):
    sign = 2 * (x.base > 0).astype(int) - 1
    center = lambda a: (
        sign * (a.groupby(x.task).transform("mean") - a).where(f.n > 1, -a)
    )
    # Round robin by within-function position, weakest margin first in each wave.
    order = f.raw.groupby(x.task).rank(method="first", ascending=False)
    return dict(
        random=f.raw * 0,
        raw=f.raw,
        local=f.local,
        signed=f.signed,
        spread=-order + f.raw.rank(pct=True) * 0.5,
        shrink=(f.signed + f.raw) / 2,
        switch=f.signed.where(f.consensus == 1, f.raw),
        same_sign=abs(x.base).groupby([x.task, sign]).transform("mean") + f.raw,
        blind=center(x.blind),
        peer=center(x.peer),
        peer_raw=-sign * x.peer,
        disagree=((x.peer > 0) != (x.base > 0)).astype(int),
        reword=-sign * x.reword,
        flip=((x.reword > 0) != (x.base > 0)).astype(int),
    )


def data(split, model):
    d = pd.read_csv(P / f"{split}.csv")
    for key in [model, MODELS[1 - MODELS.index(model)]]:
        a = pd.read_csv(P / f"{split}_{key}.csv")
        assert set(d.fingerprint) == set(a.fingerprint)
        if key != model:
            a = a[["fingerprint", "base"]].rename(columns={"base": "peer"})
        d = d.merge(a, on="fingerprint", validate="one_to_one")
    assert np.isfinite(d[["base", "peer", "blind", "reword"]]).all().all()
    return d


def flags(x):
    n = x.groupby("task").gold.transform("size")
    mixed = x.groupby("task").gold.transform("nunique") > 1
    return np.where(n == 1, "singleton", np.where(mixed, "mixed", "homogeneous"))


def error(x):
    return ((x.base > 0) != x.gold).astype(float)


def queue(x):
    k = len(x) // 4
    f = features(x[["task", "base"]])
    scores = policies(x.drop(columns="gold"), f)
    w = {m: weights(s, k) for m, s in scores.items()}
    y = error(x).to_numpy()
    by = {m: v @ y / k for m, v in w.items()}
    bound = abs(w["signed"] - w["local"]).sum() / (2 * k)
    assert abs(by["signed"] - by["local"]) <= bound + 1e-10
    return dict(
        n=len(x),
        functions=x.task.nunique(),
        k=k,
        errors=int(y.sum()),
        bound=bound,
        delta=by["signed"] - by["local"],
        **by,
    ), w


def task_rows(x, f):
    records = []
    for name, g in x.groupby("task"):
        if len(g) < 2:
            continue
        a = f.loc[g.index]
        y = error(g).to_numpy()
        hit = weights(a.signed, 1) @ y
        records.append(
            dict(
                task=name,
                project=g.project.iloc[0],
                n=len(g),
                poor=int(hit < y.mean()),
                top=hit,
                random=y.mean(),
                consensus=a.consensus.iloc[0],
                dispersion=a.dispersion.iloc[0],
                instability=a.instability.max(),
                margin=-a.raw.mean(),
                gap=a.signed.nlargest(2).diff().abs().iloc[-1],
                flips=((g.base > 0) != (g.reword > 0)).mean(),
            )
        )
    return pd.DataFrame(records)


def fit(a, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000)).fit(
        a, y
    )


def ordered(x, score, k):
    # A4 needs integral, disjoint decisions. Use digest as a deterministic secondary key.
    return x.index[np.lexsort((x.fingerprint.to_numpy(), -np.asarray(score)))[:k]]


def route(x, f, model):
    k = len(x) // 4
    past = ordered(x, f.signed, k)
    left = x.drop(past)
    ff = f.loc[left.index]
    y = error(left)
    p = model.predict_proba(ff)[:, 1]
    peer_error = ((left.peer > 0) != left.gold).astype(float)
    for name, signal in dict(
        random=None, raw=ff.raw, learned=p, continued=ff.signed, all=np.zeros(len(left))
    ).items():
        if signal is None:
            v = np.full(len(left), k / len(left))
        else:
            ids = ordered(left, signal, len(left) if name == "all" else k)
            v = left.index.isin(ids).astype(float)
        recovered = v @ y
        gained = v @ (y - peer_error)
        yield dict(
            rule=name,
            initial_hits=error(x.loc[past]).sum(),
            remaining=y.sum(),
            candidates=len(left),
            calls=v.sum(),
            coverage=v.mean(),
            lookup_hits=recovered,
            unnecessary=v.sum() - recovered,
            missed=y.sum() - recovered,
            peer_net=gained,
            peer_harm=v @ ((1 - y) * peer_error),
            peer_remaining=y.sum() - gained,
            risk_unchecked=(y.sum() - recovered) / (len(left) - v.sum())
            if name != "all"
            else np.nan,
        )


def interval(v):
    v = np.asarray(v)
    r = np.random.default_rng(10881)
    lo, hi = np.quantile(r.choice(v, (20000, len(v))).mean(1), [0.025, 0.975])
    return dict(mean=v.mean(), lo=lo, hi=hi)


def analyze(split):
    projects, strata, routing, tasks, results = [], [], [], [], []
    for model in MODELS:
        d = data(split, model)
        f = features(d[["base", "task"]])
        for project, x in d.groupby("project"):
            if len(x) < 4:
                continue
            row, w = queue(x)
            key = dict(model=model, project=project)
            projects.append(dict(**key, **row))
            for group in ("singleton", "homogeneous", "mixed"):
                mask = flags(x) == group
                for m in ["local", "signed", "raw"]:
                    strata.append(
                        dict(
                            **key,
                            stratum=group,
                            rule=m,
                            n=mask.sum(),
                            errors=error(x)[mask].sum(),
                            selected=w[m][mask].sum(),
                            hits=w[m][mask] @ error(x)[mask],
                        )
                    )
        if split == "dev":
            continue
        dev = data("dev", model)
        df = features(dev[["base", "task"]])
        reg = fit(df, error(dev))
        for project, x in d.groupby("project"):
            if len(x) < 4:
                continue
            for record in route(x, f.loc[x.index], reg):
                routing.append(dict(model=model, project=project, **record))
        tr = task_rows(dev, df)
        test = task_rows(d, f)
        cols = ["n", "consensus", "dispersion", "instability", "margin", "gap"]
        for name, c in [("static", cols), ("plus_wording", cols + ["flips"])]:
            test[name] = fit(tr[c], tr.poor).predict_proba(test[c])[:, 1]
        test["model"] = model
        tasks.extend(test.to_dict("records"))
        for name in [
            "static",
            "plus_wording",
            "flips",
            "instability",
            "dispersion",
            "consensus",
        ]:
            auc = (
                roc_auc_score(test.poor, test[name])
                if test.poor.nunique() > 1
                else np.nan
            )
            print(model, name, "task AUROC", auc)
        print(model, "poor rate", test.poor.mean())
    proj = pd.DataFrame(projects)
    for model, x in proj.groupby("model"):
        for method in x.columns[6:]:
            results.append(
                dict(
                    model=model, measure=method, projects=len(x), **interval(x[method])
                )
            )
        for method in [
            "signed",
            "shrink",
            "switch",
            "same_sign",
            "spread",
            "peer",
            "reword",
        ]:
            results.append(
                dict(
                    model=model,
                    measure=method + "_minus_raw",
                    projects=len(x),
                    **interval(x[method] - x.raw),
                )
            )
    for suffix, rows in [
        ("projects", projects),
        ("strata", strata),
        ("summary", results),
        ("routes", routing),
        ("tasks", tasks),
    ]:
        if rows:
            pd.DataFrame(rows).to_csv(
                P / f"{split}_{suffix}.csv", index=False, float_format="%.10g"
            )
    print(
        proj[
            [
                "model",
                "project",
                "n",
                "k",
                "errors",
                "signed",
                "local",
                "raw",
                "delta",
                "bound",
            ]
        ].round(3)
    )


if __name__ == "__main__":
    import sys

    analyze(sys.argv[1])
