import unittest
from collections import Counter

import numpy as np

from delegation.releases.evaluate import cross, decide
from delegation.releases.tasks import execute, generate, reference
from delegation.transfer.tasks import KEYS


class Releases(unittest.TestCase):
    def test_release_source_and_pairs(self):
        rows = list(generate())
        self.assertEqual(len(rows), 47 * 32)
        for i in range(0, len(rows), 32):
            self.assertEqual(
                Counter(r["options"].index(str(r["op"])) for r in rows[i : i + 32 : 4]),
                {k: 2 for k in range(4)},
            )
        for i in range(0, len(rows), 8):
            left = rows[i : i + 4]
            right = rows[i + 4 : i + 8]
            self.assertEqual(len({r["value"] for r in left}), 4)
            for x, y in zip(left, right):
                for k in ("project", "options", "anchor", "value"):
                    self.assertEqual(x[k], y[k])
                args = x["value"], x["anchor"]
                self.assertNotEqual(
                    reference(*args, x["op"]), reference(*args, y["op"])
                )
                for op in range(4):
                    self.assertEqual(reference(*args, op), execute(*args, op))
        self.assertTrue(execute("3.10.0", "3.9.9", 2))

    def test_interaction_bound(self):
        x = np.array([[[1, 0, 0, 0], [0, 1, 0, 0]]])
        g = np.array([[[1, -1, 0, 0], [-1, 1, 0, 0]]])
        diff, tv = cross(x, g)
        self.assertEqual(diff[0], 0.5)
        self.assertEqual(tv[0], 1)
        self.assertEqual(cross(x, g[:, ::-1])[0][0], -0.5)
        self.assertEqual(cross(x, g * 0)[0][0], 0)
        self.assertEqual(cross(x * 0 + 0.25, g)[0][0], 0)

    def test_shared_hurdle(self):
        rows = {
            (k, c): dict(edge=0.01, lo=0.002)
            for k in KEYS
            for c in ("direct", "shared", "uniform", "opposite")
        }
        self.assertEqual(decide(rows)["decision"], "replicate")
        rows["llama", "shared"]["edge"] = 0.009
        self.assertEqual(decide(rows)["decision"], "stop")
