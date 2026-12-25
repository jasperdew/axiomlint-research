"""Independent finite checks of the exploratory decomposition."""

import unittest
from itertools import combinations

import numpy as np
import pandas as pd

from followup.analysis import P, weights
from followup.mechanism import hybrid


class Mechanism(unittest.TestCase):
    def test_uniform_cutoff_enumeration(self):
        tasks = np.array(["a", "a", "a", "b", "b", "c"])
        allocation = np.array([3, 1, 1, 1, 1, 1])
        rank = np.array([1, 4, 4, 0, 1, 3])
        for k in range(1, 7):
            samples = []
            for chosen in combinations(range(1, 6), k - 1):
                take = np.zeros(6)
                take[[0, *chosen]] = 1
                w = np.zeros(6)
                for key in set(tasks):
                    mask = tasks == key
                    slots = int(take[mask].sum())
                    if slots:
                        w[mask] = weights(rank[mask], slots)
                samples.append(w)
            np.testing.assert_allclose(
                hybrid(tasks, allocation, rank, k), np.mean(samples, axis=0)
            )
            np.testing.assert_allclose(
                hybrid(tasks, allocation, allocation, k), weights(allocation, k)
            )

    def test_reconstruct_published_deltas(self):
        d = pd.read_csv(P / "mechanism.csv")
        for split in ("dev", "validation"):
            ref = pd.read_csv(P / f"{split}_projects.csv")
            a = d[d.split == split].rename(columns={"unit": "project"})
            both = ref.merge(
                a,
                on=["project", "model"],
                validate="one_to_one",
                suffixes=("_published", ""),
            )
            self.assertEqual(len(both), len(ref))
            self.assertEqual(len(both), len(a))
            for col in ("delta", "allocation", "ranking"):
                self.assertTrue(np.isfinite(both[col]).all())
            np.testing.assert_allclose(both.delta_published, both.delta, atol=1e-9)
            np.testing.assert_allclose(
                both.delta, both.allocation + both.ranking, atol=1e-9
            )
            np.testing.assert_allclose(
                both.delta, both.allocation_first + both.within_last, atol=1e-9
            )
            np.testing.assert_allclose(
                both.delta, both.within_first + both.allocation_last, atol=1e-9
            )
