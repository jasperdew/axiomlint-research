import unittest
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from followup.pair_check import evaluate, lower_bound, rules
from followup.predicates import panel
from followup.transfer import concordance


class Counterfactual(unittest.TestCase):
    def test_exact_opposites(self):
        d = pd.DataFrame(panel())
        self.assertEqual(len(d), 576)
        self.assertEqual(d.project.nunique(), 24)
        self.assertTrue((d.groupby("task").call.nunique() == 4).all())
        g = d.groupby(["project", "variant", "call"]).gold
        self.assertTrue((g.size() == 2).all() and (g.sum() == 1).all())

    def test_bound_sharp_for_every_prediction_and_label_pattern(self):
        # Exhaustive over the eight answers and all 16 admissible gold vectors.
        y = np.array(list(product([0, 1], repeat=4)), dtype=bool)
        gold = np.stack([y, ~y], axis=1)
        for a in product([0, 1], repeat=8):
            pred = np.array(a).reshape(2, 4)
            for review in (
                np.array([[1, 0, 0, 0], [0, 1, 0, 0]]),
                np.array([[0.5, 0.5, 0, 0], [0.25, 0.25, 0.25, 0.25]]),
            ):
                errors = ((pred != gold) * (1 - review)).sum(axis=(1, 2))
                self.assertAlmostEqual(lower_bound(pred, review), errors.min())

    def test_conflict_detects_pair_but_can_miss_original_and_lose_yield(self):
        s = np.array([[3.0, 0.1], [2.0, -1.0]])
        g = np.array([[1, 0], [0, 1]])
        d = {r["rule"]: r for r in evaluate(s, g)}
        self.assertEqual(d["conflict"]["hit"], 1)
        self.assertEqual(d["conflict"]["original"], 0)
        self.assertEqual(d["weakest"]["found"], 2)
        tied = rules(np.array([[1.0, -1.0], [-1.0, 1.0]]))
        np.testing.assert_allclose(tied["conflict"], [0.5, 0.5])

    def test_cluster_auc_matches_explicit_repetition(self):
        t = pd.DataFrame(
            {
                "project": [0, 0, 1, 2, 2],
                "missed": [0, 1, 0, 1, 1],
                "score": [0, 1, 1, 0, 2],
            }
        )
        w = np.zeros((2, 24))
        w[0, :3] = [1, 2, 3]
        w[1, 1] = 1
        a = concordance(t, "score", w)
        r = t.loc[t.index.repeat(w[0, t.project].astype(int))]
        self.assertAlmostEqual(a[0], roc_auc_score(r.missed, r.score))
        self.assertTrue(np.isnan(a[1]))


class AlertTool(unittest.TestCase):
    def test_exact_cli_matches_all_controlled_pairs(self):
        from followup.alert import alerts
        from followup.analysis import MODELS, P

        for model in MODELS:
            d = pd.read_csv(P / f"fixed_{model}.csv")
            for _, a in d.groupby(["project", "variant"]):
                scores = a.base.to_numpy().reshape(2, 4)
                rows = [
                    {"id": str(j), "task": "x", "score": u, "opposite": v}
                    for j, (u, v) in enumerate(scores.T)
                ]
                result = next(alerts(rows))
                bound = next(evaluate(scores, a.gold.to_numpy().reshape(2, 4)))["lower"]
                from fractions import Fraction

                self.assertAlmostEqual(
                    float(Fraction(result["lower_expected_errors"])), bound
                )

    def test_unflagged_is_not_safe(self):
        from followup.alert import alerts

        row = {"id": "1", "task": "x", "score": 2, "opposite": -1}
        self.assertEqual(next(alerts([row]))["status"], "inconclusive")
        with self.assertRaises(ValueError):
            next(alerts([row, row]))
