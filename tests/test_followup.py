import itertools
import unittest
import numpy as np
import pandas as pd
from followup.analysis import features, weights
from followup.generated import parse
from followup.collect import parse_example
import doctest


class Checks(unittest.TestCase):
    def test_exact_penalty_and_queue_bound(self):
        for scores in itertools.product([-2.0, 0.0, 1.0], repeat=4):
            x = pd.DataFrame(dict(task=["a"] * 4, base=scores))
            f = features(x)
            s = np.asarray(scores)
            for i, v in enumerate(s):
                penalty = 2 * np.mean(np.abs(s) * ((s > 0) != (v > 0)))
                self.assertAlmostEqual(f.local[i] - f.signed[i], penalty)
            d = weights(f.signed, 1) - weights(f.local, 1)
            self.assertAlmostEqual(d @ (d > 0), abs(d).sum() / 2)
            self.assertAlmostEqual(sum(d), 0)

    def test_singleton_and_pair(self):
        x = pd.DataFrame(dict(task=["a", "b", "b"], base=[2.0, 4.0, -2.0]))
        f = features(x)
        np.testing.assert_equal(f.signed.to_numpy(), [-2, -3, -3])
        np.testing.assert_equal(f.local.to_numpy(), [-2, -1, 1])
        np.testing.assert_equal(weights(f.signed, 2), [1, 0.5, 0.5])
        with self.assertRaises(ValueError):
            weights([np.nan], 1)

    def test_neighbor_removal(self):
        x = pd.DataFrame(dict(task=["a"] * 4, base=[3.0, 4.0, -1.0, 12.0]))
        f = features(x)
        for i in x.index:
            ds = [
                abs(f.signed[i] - features(x.drop(j)).signed[i])
                for j in x.index
                if i != j
            ]
            self.assertAlmostEqual(f.instability[i], max(ds))

    def test_parse(self):
        seen = set()
        for line, expected in [
            ("assert f(1) == True", "valid"),
            ("assert f(1) == False", "duplicate"),
            ("assert f(1) == 1", "non_boolean"),
            ("assert f(123456) == True", "out_of_domain"),
            ("assert f(evil()) == False", "malformed"),
            ("", "missing"),
        ]:
            self.assertEqual(parse(line, seen)[0], expected)
        self.assertIsNone(parse_example(doctest.Example("wrong(1)", "True"), "right"))
        with self.assertRaises(ValueError):
            parse_example(doctest.Example("right(evil())", "True"), "right")


class Schedule(unittest.TestCase):
    def test_balance(self):
        from followup.review.design import schedule
        from collections import Counter

        plan = pd.DataFrame(schedule(37, 2))
        self.assertEqual(len(plan), 128)
        self.assertTrue((plan.groupby(["pack", "period", "policy"]).size() == 1).all())
        pairs = Counter()
        for _, g in plan.groupby("person"):
            self.assertEqual(g.pack.nunique(), 4)
            self.assertEqual(g.policy.nunique(), 4)
            pairs.update(zip(g.policy, g.policy[1:]))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(set(pairs.values()), {8})


class Audit(unittest.TestCase):
    def test_exact_coverage(self):
        from fractions import Fraction
        from followup.safety import upper, probability

        for n in range(1, 16):
            for m in range(n + 1):
                bounds = [upper(n, m, x) for x in range(m + 1)]
                for total in range(n + 1):
                    miss = sum(
                        probability(n, total, m, x)
                        for x, u in enumerate(bounds)
                        if total - x > u
                    )
                    self.assertLessEqual(miss, Fraction(1, 20))
        self.assertEqual(upper(100, 0, 0), 100)
        self.assertEqual(upper(100, 100, 10), 0)
