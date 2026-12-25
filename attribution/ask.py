"""One step of the independent audit on a two-function queue."""

import argparse
import json

import numpy as np

from attribution.certificate import answer, bounds, planner
from attribution.forecast import EPS, coefficients, predict, train
from attribution.panel import MODELS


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
    print(json.dumps(advise(a.model, np.array(a.margins), a.state), indent=2))


if __name__ == "__main__":
    main()
