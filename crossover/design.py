"""Label-free scheduling and complete crossover of frozen four-call functions."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def priority(x, rule):
    x = np.asarray(x, float)
    if x.shape[-1] != 4 or not np.isfinite(x).all():
        raise ValueError("Four finite scores required per task")
    raw = -np.abs(x)
    avg = lambda a: a.mean(axis=-1, keepdims=True)
    if rule == "raw":
        return raw
    if rule == "local":
        return raw - avg(raw)
    if rule == "signed":
        return raw + np.where(x > 0, 1, -1) * avg(x)
    raise ValueError(rule)


def top(x, k):
    cut = np.partition(x, -k, axis=-1)[..., -k, None]
    sure = x > cut
    tied = x == cut
    return sure + tied * (
        (k - sure.sum(-1, keepdims=True)) / tied.sum(-1, keepdims=True)
    )


def seats(x, z, rule, quota=False):
    """For every focal x and every competitor z, return marginal focal weights."""
    a, b = priority(x, rule), priority(z, rule)
    n, m = len(x), len(z)
    if quota:
        return np.broadcast_to(top(a, 1)[:, None, :], (n, m, 4))
    both = np.concatenate(
        (
            np.broadcast_to(a[:, None, :], (n, m, 4)),
            np.broadcast_to(b[None, :, :], (n, m, 4)),
        ),
        axis=2,
    )
    return top(both, 2)[:, :, :4]


def match(bank):
    """Maximum-cardinality match under a caliper, then minimize sorted margin distance."""
    unanimous = (bank > 0).all(1) | (bank <= 0).all(1)
    u, m = np.flatnonzero(unanimous), np.flatnonzero(~unanimous)
    a = np.sort(abs(bank), axis=1)
    cost = abs(a[u, None, :] - a[None, m, :]).mean(-1)
    scale = max(float(np.median(abs(bank))), 1e-8)
    distance = cost / scale
    i, j = linear_sum_assignment(np.where(distance <= 0.75, distance, len(bank) + 1))
    take = distance[i, j] <= 0.75
    return u[i[take]], m[j[take]], distance[i[take], j[take]]


def tasks(x, bank, y):
    """Difference in signed-minus-local inclusion, mixed minus unanimous."""
    u, m, _ = match(bank)
    if not len(u):
        raise ValueError("No feasible matches")
    pool = bank[np.r_[u, m]]
    diff = seats(x, pool, "signed") - seats(x, pool, "local")
    shift = (diff[:, len(u) :] - diff[:, : len(u)]).mean(axis=1)
    wrong = (x > 0) != y
    return (shift * wrong).sum(1) / np.maximum(wrong.sum(1), 1), wrong.any(1)
