import unittest

import numpy as np
import pandas as pd

from research.local_uncertainty import hits, rankings


class LocalUncertaintyTest(unittest.TestCase):
    def test_constant_predictions_match_even_with_interleaved_groups(self):
        raw, local, signed = rankings(pd.Series([4, -2, 2, -4]), pd.Series(list("abab")))
        np.testing.assert_array_equal(raw, [-4, -2, -2, -4])
        np.testing.assert_array_equal(local, [-1, 1, 1, -1])
        np.testing.assert_array_equal(signed, local)

    def test_opposite_predictions_can_differ(self):
        _, local, signed = rankings(pd.Series([4, -2]), pd.Series(["a", "a"]))
        np.testing.assert_array_equal(local, [-1, 1])
        np.testing.assert_array_equal(signed, [-3, -3])

    def test_budget_boundary_shares_ties(self):
        self.assertEqual(hits(np.array([1, 1, -1, -2]), np.array([1, 0, 0, 1])), .5)
