"""Exact bounds on attribution with partial labels. Arguments are error bits."""

from functools import lru_cache

import numpy as np
import pandas as pd

from attribution.evaluate import summarize, verify_digest
from attribution.forecast import EPS, MAPS, coefficients, pool, save, scores
from attribution.panel import MODELS, P


def bounds(v, state):
    """Minimum and maximum linear contrast. A -1 marks an unknown error."""
    low = high = 0.0
    for a, b in zip(v, state, strict=True):
        if b == -1:
            low += min(0.0, a)
            high += max(0.0, a)
        elif b == 0 or b == 1:
            low += a * b
            high += a * b
        else:
            raise ValueError("state bits must be -1, 0 or 1")
    return low, high


def answer(v, state):
    lo, hi = bounds(v, state)
    if lo > EPS:
        return True
    if hi <= EPS:
        return False
    return None


def fill(state, i, bit):
    return state[:i] + (int(bit),) + state[i + 1 :]


def planner(v, p):
    """An adaptive policy. Its recursion receives no held-out labels."""

    @lru_cache(maxsize=None)
    def step(state):
        if answer(v, state) is not None:
            return 0.0, None
        best = float("inf")
        index = None
        for i, b in enumerate(state):
            if b != -1:
                continue
            val = (
                1
                + (1 - p[i]) * step(fill(state, i, 0))[0]
                + p[i] * step(fill(state, i, 1))[0]
            )
            if val < best - 1e-12:
                best, index = val, i
        return best, index

    return step


def inspect(s, l, e, p):
    c = s - l
    v = c - 2 * np.repeat(c.reshape(2, 4).mean(1), 4)
    state = tuple(int(b) if a > 0 else -1 for a, b in zip(s + l, e))
    truth = bool(v @ e > EPS)
    step = planner(v, p)

    @lru_cache(maxsize=None)
    def random_cost(t):
        result = answer(v, t)
        if result is not None:
            assert result == truth
            return 0.0, 0
        paths = [random_cost(fill(t, i, e[i])) for i, b in enumerate(t) if b == -1]
        return 1 + sum(a for a, _ in paths) / len(paths), 1 + min(b for _, b in paths)

    def simulate(adaptive):
        t = state
        order = []
        while answer(v, t) is None:
            i = step(t)[1] if adaptive else t.index(-1)
            order.append(i)
            t = fill(t, i, e[i])
        assert answer(v, t) == truth
        return len(order), "-".join(map(str, order))

    cost, path = simulate(True)
    random, best = random_cost(state)
    assert best <= cost <= state.count(-1)
    result = dict(
        initial=8 - state.count(-1),
        unresolved=answer(v, state) is None,
        exhaustive=state.count(-1),
        random=random,
        first=simulate(False)[0],
        adaptive=cost,
        path=path,
        oracle=best,
        total=8 - state.count(-1) + cost,
        forecast_cost=step(state)[0],
        vs_random=random - cost,
        vs_all=state.count(-1) - cost,
    )
    random_cost.cache_clear()
    step.cache_clear()
    return result


def main():
    verify_digest()
    obs = pd.read_csv(P / "pools.csv")
    risk = pd.read_csv(P / "risks.csv", float_precision="round_trip")
    results = []
    for model in MODELS:
        q = obs[(obs.model == model) & obs.win]
        if q.empty:
            continue
        x = scores(model).full.to_numpy().reshape(-1, 4)
        w = coefficients(pool(x, q))
        p = pool(risk[risk.model == model].full.to_numpy().reshape(-1, 4), q).reshape(
            -1, 8
        )
        for k, r in enumerate(q.itertuples()):
            row = inspect(w["signed"][k], w["local"][k], MAPS[r.world], p[k])
            assert not row["unresolved"] or r.strict_ambiguity
            results.append(
                dict(model=model, source=r.source, block=r.block, i=r.i, j=r.j, **row)
            )
    df = pd.DataFrame(results)
    save(df, "checks.csv")
    summary = []
    idx = pd.read_csv(P / "index.csv")
    for (model, source), d in df.groupby(["model", "source"]):
        n = idx.loc[idx.source == source, "block"].nunique()
        for col in df.columns[5:]:
            if col == "path":
                continue
            summary.append(
                dict(
                    model=model,
                    source=source,
                    metric=col,
                    **summarize(d[col], d.block, n),
                )
            )
    save(pd.DataFrame(summary), "cost.csv")


if __name__ == "__main__":
    main()
