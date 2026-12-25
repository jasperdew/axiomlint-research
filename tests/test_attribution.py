import unittest
from itertools import permutations, product

import numpy as np
import pandas as pd

from attribution.ask import advise
from attribution.certificate import answer, bounds, inspect, planner
from attribution.evaluate import concordance, score_pools, summarize
from attribution.forecast import (
    MAPS,
    coefficients,
    forecast,
    grouping,
    integrate,
    worlds,
)
from attribution.panel import compatible, programs


class OutputTests(unittest.TestCase):
    def test_program_panel_and_dialect(self):
        rows = list(programs())
        self.assertEqual(len(rows), 1536)
        self.assertEqual(len({r[5] for r in rows}), 1536)
        self.assertEqual(len({r[2] for r in rows}), 384)
        self.assertEqual(len({r[1] for r in rows}), 48)
        for version in [None, "7", "=2020", "4,<=2020", "=3,7,<=2020"]:
            self.assertTrue(compatible(version))
        for version in ["<=2019", "=7", "9999", "6,<=2019"]:
            self.assertFalse(compatible(version))

    def test_pairing_keeps_sources_separate(self):
        idx = pd.DataFrame(
            dict(
                task=np.repeat(np.arange(6), 4),
                source=np.repeat(["a", "b"], 12),
                block=0,
            )
        )
        pairs = grouping(idx)
        self.assertEqual(len(pairs), 6)
        self.assertTrue((pairs.i // 3 == pairs.j // 3).all())

    def test_relocation_expectation(self):
        x = np.array([[[1.0, -2.0, 1.5, 2.5], [1.0, 2.0, 3.0, 4.0]]])
        c = coefficients(x)
        e = np.array([0, 1, 1, 1, 0, 1, 0, 0])
        maps = [
            list(a) + list(b)
            for a, b in product(permutations(e[:4]), permutations(e[4:]))
        ]
        self.assertAlmostEqual(
            (np.array(maps) @ c["gain"][0]).mean(), c["allocation"][0] @ e
        )
        np.testing.assert_allclose(c["within"].reshape(-1, 4).sum(1), 0)
        np.testing.assert_allclose(
            (c["quota"] - c["quota_local"]).reshape(-1, 4).sum(1), 0
        )

    def test_exhaustive_conditional_probabilities(self):
        x = np.random.default_rng(77).normal(size=(16, 2, 4))
        c = coefficients(x)
        g, d, l = worlds(c)
        p = np.random.default_rng(5).uniform(0.05, 0.95, (len(g), 8))
        pred, joint, loss = integrate(p, g, d, l)
        for i, v in enumerate(p):
            mass = np.where(MAPS == 1, v, 1 - v).prod(1)
            self.assertAlmostEqual(loss[i], mass[l[i]].sum())
            self.assertAlmostEqual(joint[i], mass[g[i] & d[i]].sum())
            if g[i].any():
                self.assertAlmostEqual(pred[i], joint[i] / mass[g[i]].sum())
            else:
                self.assertTrue(np.isnan(pred[i]))

    def test_blind_forecast_then_label_join(self):
        rng = np.random.default_rng(888)
        x = rng.normal(size=(8, 4))
        risk = {"full": rng.random(x.shape)}
        pairs = grouping(
            pd.DataFrame(dict(task=np.repeat(np.arange(8), 4), source="one", block=0))
        )
        q = forecast(x, risk, pairs)
        self.assertNotIn("world", q)
        y = rng.random(x.shape) > 0.5
        a = score_pools(q.copy(), x, y, risk["full"])
        b = score_pools(q.copy(), x, ~y, risk["full"])
        np.testing.assert_allclose(a.gain, -b.gain, atol=1e-12)
        np.testing.assert_allclose(a.full, b.full, equal_nan=True)
        for t in a[a.strict_ambiguity].itertuples():
            c = coefficients(x[[t.i, t.j]][None, :, :])
            for w in [t.world_loc, t.world_other]:
                self.assertAlmostEqual(c["signed"][0] @ MAPS[w], t.signed)
                self.assertAlmostEqual(c["local"][0] @ MAPS[w], t.local)
            self.assertTrue(worlds(c)[1][0, t.world_loc])
            self.assertFalse(worlds(c)[1][0, t.world_other])

    def test_rank_and_cluster_mean(self):
        y = np.array([True, False, True, False])
        v = np.array([0.5, 0.5, 0.9, 0.4])
        self.assertEqual(
            concordance(y, v, np.array([True, True, False, False]), True), 0.75
        )
        self.assertTrue(np.isnan(concordance(y, v, y, True)))
        a = summarize([1, 1, 0, np.nan], [0, 0, 1, 2], 3)
        self.assertAlmostEqual(a["mean"], 2 / 3)
        self.assertEqual(a["blocks"], 2)
        self.assertLess(a["valid"], 20000)


class ExactAudit(unittest.TestCase):
    def test_bounds_sharp_for_all_partial_states(self):
        v = np.array([0.5, -0.5, 0.25, -0.25, 0.0, 0.0, 0.125, -0.125])
        values = MAPS @ v
        for t in product([-1, 0, 1], repeat=5):
            state = t + (-1,) * 3
            use = ((np.array(state) == -1) | (MAPS == state)).all(1)
            self.assertEqual(bounds(v, state), (values[use].min(), values[use].max()))

    def test_stopping_and_choice(self):
        v = np.array([1.0, 1.0, 0.0])
        step = planner(v, np.array([0.05, 0.8, 0.99]))
        cost, i = step((-1, -1, -1))
        self.assertEqual(i, 1)
        self.assertAlmostEqual(cost, 1.2)
        self.assertIs(answer(v, (-1, 1, -1)), True)
        self.assertIs(answer(v, (0, 0, -1)), False)
        self.assertIsNone(answer(v, (0, -1, -1)))

    def test_identical_inspected_errors_opposite_attribution(self):
        s = np.array([0.5, 0.5, 0, 0, 0, 0, 0, 0])
        l = np.array([0.5, 0, 0, 0, 0.5, 0, 0, 0])
        p = np.full(8, 0.5)
        for e in [
            np.array([0, 1, 0, 0, 0, 0, 0, 0]),
            np.array([0, 1, 1, 1, 0, 0, 0, 0]),
        ]:
            result = inspect(s, l, e, p)
            self.assertTrue(result["unresolved"])
            self.assertLessEqual(result["total"], 8)
            self.assertAlmostEqual((s - l) @ e, 0.5)
        self.assertEqual(
            advise("llama", np.ones(8), "00000000")["status"], "no strict gain"
        )
        with self.assertRaises(ValueError):
            advise("llama", np.ones(8), "0000")

    def test_strict_opposites_with_same_confusion_matrix(self):
        from attribution.stress import alternatives

        x = np.array([[[-2, -1, -4, -6], [-6, -2, -2, 1]]])
        c = coefficients(x)
        a, b = MAPS[[140, 176]]
        np.testing.assert_array_equal(a, [1, 0, 0, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(b, [1, 0, 1, 1, 0, 0, 0, 0])
        for e in [a, b]:
            self.assertAlmostEqual(c["signed"][0] @ e, 0.5)
            self.assertAlmostEqual(c["local"][0] @ e, 0)
            self.assertTrue(alternatives(x, c, e[None, :])["strict"][0])
        np.testing.assert_allclose(
            c["allocation"] @ np.stack([a, b]).T, [[-0.125, 0.375]]
        )
        self.assertEqual(advise("llama", x.ravel(), "10?????0")["status"], "check next")
        self.assertTrue(advise("llama", x.ravel(), "1000???0")["localization_dominant"])
        self.assertFalse(
            advise("llama", x.ravel(), "10110000")["localization_dominant"]
        )


class Polarity(unittest.TestCase):
    def test_intervention_is_only_mapping_and_order(self):
        from attribution.polarity import inputs

        a = inputs("normal")
        b = inputs("inverse")
        self.assertEqual(len(a), 768)
        for u, v in zip(a, b, strict=True):
            self.assertEqual(u["uid"], v["uid"])
            self.assertEqual(u["call"], v["call"])
            for k in ("first", "last"):
                self.assertEqual(
                    u[k]
                    .replace("True", "@")
                    .replace("False", "True")
                    .replace("@", "False"),
                    v[k],
                )
            self.assertEqual(
                sorted(u["first"].rstrip(".").split(". ")),
                sorted(u["last"].rstrip(".").split(". ")),
            )


class Preview(unittest.TestCase):
    def test_ambiguity_is_structural(self):
        from attribution.ask import preview

        no_change = preview("gemma", np.arange(1.0, 9.0))
        self.assertFalse(no_change["possible_gain"])
        self.assertIsNone(no_change["estimated_localization_given_gain"])
        out = preview("llama", np.array([-2, -1, -4, -6, -6, -2, -2, 1.0]))
        self.assertTrue(out["ambiguous_if_gain"])
        self.assertTrue(0 < out["estimated_localization_given_gain"] < 1)
