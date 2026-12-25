import unittest
from collections import Counter

import numpy as np

from delegation.history.evaluate import crossed_priorities, locked
from delegation.history.tasks import P, execute, generate, reference


class History(unittest.TestCase):
    def test_external_projects_and_balanced_complements(self):
        names = set((P / "projects.txt").read_text().split())
        self.assertFalse(
            names.intersection((P.parent / "releases/projects.txt").read_text().split())
        )
        data = list(generate())
        self.assertEqual(len(data), 768)
        for i in range(0, len(data), 16):
            self.assertEqual(
                Counter(r["options"].index(str(r["op"])) for r in data[i : i + 16 : 4]),
                {j: 1 for j in range(4)},
            )
        for i in range(0, len(data), 8):
            left = data[i : i + 4]
            right = data[i + 4 : i + 8]
            self.assertEqual(sum(r["value"] < r["anchor"] for r in left), 2)
            for x, y in zip(left, right):
                args = x["value"], x["anchor"]
                self.assertEqual(x["call"], y["call"])
                self.assertNotEqual(*args)
                self.assertNotEqual(execute(*args, x["op"]), execute(*args, y["op"]))
                for j in range(4):
                    self.assertEqual(execute(*args, j), reference(*args, j))

    def test_peer_and_rule_axes(self):
        x = np.ones((2, 1, 2, 4))
        for i in range(2):
            for j in range(2):
                x[i, 0, j, 2 * i + j] = 0
        t = crossed_priorities(x)
        for i, k in enumerate(("own", "opposite", "peer", "peer_opposite")):
            self.assertEqual(t[k][0, 0, 0, i], 1)

    def test_author_gate(self):
        rows = {
            (k, c): dict(edge=0.011, lo=0.001)
            for k in ("llama", "q15", "joint")
            for c in ("direct", "uniform", "opposite", "peer")
        }
        self.assertTrue(locked(rows)["author_specific"])
        rows["llama", "peer"]["lo"] = 0
        self.assertTrue(locked(rows)["rule_sensitive"])
        self.assertFalse(locked(rows)["author_specific"])
        rows["llama", "opposite"]["edge"] = 0.009
        self.assertFalse(locked(rows)["rule_sensitive"])
