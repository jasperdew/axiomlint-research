import unittest

import numpy as np
import pandas as pd

from crossover.analysis import fill, intervention, policies
from crossover.design import match, priority, seats, top
from crossover.models import MODELS, P
from followup.mechanism import hybrid


class Crossover(unittest.TestCase):
    def test_fill_matches_hypergeometric(self):
        rng = np.random.default_rng(108)
        a, b = rng.integers(-2, 3, (2, 96, 8))
        ref = [hybrid(np.repeat([0, 1], 4), x, y, 2) for x, y in zip(a, b)]
        np.testing.assert_allclose(fill(a, b), ref, atol=1e-12)
        np.testing.assert_allclose(fill(a, a), top(a, 2), atol=1e-12)

    def test_crossover_negative_controls(self):
        rng = np.random.default_rng(199)
        x = rng.normal(size=(28, 4))
        z = rng.normal(size=(30, 4))
        for rule in ("local", "signed"):
            p = seats(x, z, rule)
            np.testing.assert_allclose(p, seats(-x, -z, rule))
            q = seats(x, z, rule, True)
            np.testing.assert_allclose(q, np.broadcast_to(q[:, 0:1], q.shape))
        self.assertTrue(
            (seats(x, z, "signed") >= seats(x, abs(z), "signed") - 1e-9).all()
        )
        np.testing.assert_allclose(seats(x, z, "local"), seats(x, abs(z), "local"))

    def test_degenerate_bank_and_caliper(self):
        self.assertEqual(len(match(np.ones((8, 4)))[0]), 0)
        bank = np.array([[1, 1, 1, 1], [-1, 1, 1, 1], [9, 9, 9, 9], [-8, 1, 1, 1]])
        u, m, d = match(bank)
        self.assertEqual(list(u), [0])
        self.assertEqual(list(m), [1])
        self.assertEqual(list(d), [0.0])

    def test_integrated_fixture(self):
        rng = np.random.default_rng(55)
        bank = np.vstack([np.ones((20, 4)), np.tile([1, 1, -1, 1], (20, 1))])
        x = rng.normal(size=(16, 4))
        err = rng.random(x.shape) > 0.5
        meta = pd.DataFrame(
            {"task": range(16), "cluster": np.arange(16) // 4, "domain": "a"}
        )
        r, *_ = intervention(meta, x, err, bank, "test", "fixture")
        self.assertAlmostEqual(r["fixed_shift"], 0)
        g = policies(x, err, rng.random(x.shape), np.arange(16).reshape(-1, 2))
        np.testing.assert_allclose(g.delta, g.allocation + g.ranking)
        np.testing.assert_allclose(
            g.quota_local,
            ((top(priority(x, "local"), 1) * err).sum(1)).reshape(-1, 2).mean(1),
        )

    def test_pinned_ids(self):
        for model in MODELS:
            d = pd.read_csv(P / f"bank_{model}.csv")
            self.assertEqual(d.uid.nunique(), 576)
            self.assertTrue(np.isfinite(d.score).all())


class SecondaryChecks(unittest.TestCase):
    def test_jackknife_counts_internal_edges_once(self):
        from itertools import combinations

        from crossover.contrasts import leave_one

        labels = np.array([0, 0, 1, 1, 1, 2, 3])
        pairs = np.array(list(combinations(range(len(labels)), 2)))
        v = np.arange(len(pairs), dtype=float)
        expected = [v[(labels[pairs] != k).all(1)].mean() for k in np.unique(labels)]
        np.testing.assert_allclose(leave_one(v, pairs, labels), expected)

    def test_dual_reference_and_design(self):
        from crossover.contracts import controlled

        d = pd.DataFrame(controlled())
        self.assertEqual(len(d), 768)
        self.assertTrue(d.groupby("task").size().eq(4).all())
        self.assertTrue(d.groupby("cluster").call.nunique().eq(16).all())
        self.assertEqual(d.cluster.nunique(), 48)
        self.assertEqual(d.domain.nunique(), 6)

    def test_partition_penalty_and_sign_flip(self):
        x = np.array([[1.0, -0.5, 2.0, -3.0], [-4.0, -2.0, -1.0, -1.0]])
        other = np.sign(x[:, :, None]) != np.sign(x[:, None, :])
        penalty = (other * abs(x[:, None, :])).sum(2) / 2
        np.testing.assert_allclose(
            priority(x, "local") - priority(x, "signed"), penalty
        )
        np.testing.assert_array_equal(priority(x, "signed"), priority(-x, "signed"))

    def test_three_way_interaction_is_shared_equally(self):
        from itertools import product

        from crossover.diagnose import split_gap

        cells = {
            (a, b, c): np.array([3 * a + 6 * a * b + 12 * a * b * c, -3 * a * b * c])
            for a, b, c in product(range(2), repeat=3)
        }
        np.testing.assert_allclose(split_gap(cells), [[10, -1], [7, -1], [4, -1]])

    def test_common_item_mask_excludes_disagreements(self):
        from crossover.analysis import conditional

        x = np.array([[0.1, 0.9, 0.3, 0.4], [0.2, 0.8, 0.1, 0.7]])
        a = np.array([[1, 0, 0, 1], [1, 0, 1, 0]], dtype=bool)
        b = np.array([[1, 1, 0, 0], [0, 1, 0, 1]], dtype=bool)
        v = conditional(x, a & b) - conditional(x, ~(a | b))
        np.testing.assert_allclose(v, [-0.2, np.nan])
