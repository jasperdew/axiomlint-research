import json
import unittest

import numpy as np
import pandas as pd

from delegation.diagnostics import crossing
from delegation.evaluate import outcomes, panel, route
from delegation.tasks import P, generate, reference, run_tool
from delegation.verify import alternatives


class Delegation(unittest.TestCase):
    def test_locked_panel_and_counterbalance(self):
        rows = list(generate())
        self.assertEqual(rows, json.loads((P / "tasks.json").read_text()))
        self.assertEqual(len({t["call"] for t in rows}), 512)
        self.assertEqual(len({t["spec"] for t in rows}), 128)
        for i in range(0, len(rows), 16):
            orders = [r["options"].index(r["op"]) for r in rows[i : i + 16 : 4]]
            self.assertEqual(sorted(orders), [0, 1, 2, 3])

    def test_executor_and_references(self):
        for r in generate():
            for op in range(4):
                args = (r["stat"], op, r["x"], r["t"])
                self.assertEqual(run_tool(*args), reference(*args))
        for op, truth in enumerate((False, True, False, True)):
            self.assertEqual(run_tool(0, op, [-3, 1, 4], 2), truth)
        with self.assertRaises(ValueError):
            run_tool(0, -1, [0], 0)

    def test_tied_and_unconstrained_routes(self):
        x = np.array([[-1.0, 1.0, -2.0, 4.0]])
        t = np.array([[8, 8, 7, 10]])
        q = np.array([[0.0, 2.0, -3.0, 2.0]])
        w = route(x, t, q)
        group = [
            dict(direct=d, direct_tokens=n, request=a)
            for d, n, a in zip(x[0], t[0], q[0])
        ]
        for name, value in w.items():
            branches = alternatives(group, name)
            average = [sum(i in b for b in branches) / len(branches) for i in range(4)]
            np.testing.assert_array_equal(value[0], average)
        np.testing.assert_array_equal(w["requested"], [[0, 1, 0, 1]])
        np.testing.assert_array_equal(w["margin"], [[0.5, 0.5, 0, 0]])

    def test_break_even(self):
        self.assertEqual(crossing(0.01, 0.01), (0, 1))
        self.assertTrue(np.isnan(crossing(0, 0)[0]))
        np.testing.assert_allclose(crossing(0.0, 0.02), (0.5, 1))
        np.testing.assert_allclose(crossing(0.02, 0), (0, 0.5))

    def test_perfect_binding_and_cost_conservation(self):
        tasks = list(generate())
        scores = np.tile([-1.0, 2.0, -3.0, 4.0], 128)
        f = pd.DataFrame(tasks)
        f["chosen_op"] = f.op
        for col in ["direct", "request", "review"]:
            f[col] = scores
            f[col + "_tokens"] = 10
        f["binding_tokens"] = 7
        for k, w in route(
            *[
                f[c].to_numpy().reshape(-1, 4)
                for c in ("direct", "direct_tokens", "request")
            ]
        ).items():
            f["weight_" + k] = w.ravel()
        data = outcomes(f)
        rows, _, _, metrics = panel(data, "fixture")
        d = {(r["arm"], r["policy"]): r for r in rows}
        self.assertEqual(metrics["regret"], 0)
        self.assertEqual(d["tool", "always"]["accuracy"], 1)
        self.assertEqual(d["tool", "explicit"]["extra_prompts"], 640)
        self.assertEqual(d["tool", "requested"]["calls"], 256)
        self.assertEqual(d["review", "margin"]["extra_tokens"], 1280)
        self.assertEqual(d["review", "always"]["mean"], 0)
        self.assertEqual(d["tool", "always"]["extra_tokens"], 896)
