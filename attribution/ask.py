"""One step of the independent audit on a two-function queue."""

import argparse
import json

import numpy as np
import pandas as pd

from attribution.certificate import answer, bounds, planner
from attribution.forecast import EPS, coefficients, forecast, predict, train
from attribution.panel import MODELS


def preview(model, x):
    """Output-only diagnostics. No item labels enter this call."""
    pairs = pd.DataFrame(dict(i=[0], j=[1]))
    x = x.reshape(2, 4)
    risks = predict(train(model)[0], x)
    f = forecast(x, risks, pairs).iloc[0]
    return dict(
        possible_gain=bool(f.possible),
        changes_allocation=bool(f.reallocated),
        ambiguous_if_gain=bool(f.ambiguous),
        estimated_loss_probability=float(f.full_loss),
        estimated_localization_given_gain=float(f.full) if f.possible else None,
        scope="Research forecast only. Does not authorize skipping verification.",
    )


def advise(model, x, state):
    if len(state) != 8 or set(state) - set("01?"):
        raise ValueError("Use eight characters from 01?")
    known = tuple(-1 if t == "?" else int(t) for t in state)
    w = coefficients(x.reshape(1, 2, 4))
    union = (w["signed"][0] + w["local"][0]) > 0
    needed = [i for i in range(8) if union[i] and known[i] < 0]
    if needed:
        return dict(status="check union first", indices=needed)
    gain = bounds(w["gain"][0], known)[0]
    if gain <= EPS:
        return dict(status="no strict gain", gain=gain)
    v = (w["within"] - w["allocation"])[0]
    result = answer(v, known)
    out = dict(gain=gain, range_of_W_minus_A=bounds(v, known))
    if result is not None:
        return dict(**out, status="certified", localization_dominant=result)
    p = predict(train(model)[0], x.reshape(2, 4))["full"].ravel()
    expected, i = planner(v, p)(known)
    return dict(**out, status="check next", index=i, expected_remaining=expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--preview", action="store_true", help=preview.__doc__)
    parser.add_argument(
        "state", help="eight characters in input order, 1 error, 0 correct, ? unknown"
    )
    parser.add_argument(
        "margins",
        nargs=8,
        type=float,
        help="four margins per function, indices start at zero",
    )
    a = parser.parse_args()
    if a.preview and a.state != "????????":
        parser.error("Use ???????? in preview mode")
    x = np.array(a.margins)
    out = preview(a.model, x) if a.preview else advise(a.model, x, a.state)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
