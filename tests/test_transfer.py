import unittest

from delegation.transfer.evaluate import CONTROLS, decide
from delegation.transfer.tasks import KEYS, PANELS, execute, generate, reference
from delegation.transfer.verify import choices


class Transfer(unittest.TestCase):
    def test_calendar_boundaries(self):
        for a, v in [
            ("2024-02-24", "2024-03-02"),
            ("2000-02-29", "1999-12-30"),
            ("1900-02-28", "1900-03-07"),
            ("2001-01-01", "2001-01-01"),
        ]:
            for op in range(4):
                args = "date", v, a, op
                self.assertEqual(execute(*args), reference(*args, {}))
        self.assertTrue(execute("date", "2024-03-02", "2024-02-24", 3))
        self.assertFalse(execute("date", "1900-03-07", "1900-02-27", 3))

    def test_literal_edge_cases(self):
        for a in ("Lib", "IB", "py", ".py", "longer than the path"):
            for op in range(4):
                args = "path", "Lib/file.py", a, op
                self.assertEqual(execute(*args), reference(*args, {}))

    def test_disjoint_sampling(self):
        norm = {f"{i:04X}": () for i in range(700)}
        paths = [f"foo/{i}.py" for i in range(700)]
        rows = [r for p in (1, 2) for r in generate(p, norm, paths)]
        self.assertEqual(len(set(r["uid"] for r in rows)), 1920)
        for d in PANELS[:2]:
            self.assertEqual(
                len(set(r["value"] for r in rows if r["domain"] == d)), 640
            )

    def test_tied_selection(self):
        g = [dict(direct=x) for x in [-1, 1, 2, 3]]
        self.assertEqual(choices(g, "margin"), [0, 1])
        self.assertEqual(choices(g, "review"), [0])

    def test_interim(self):
        def stop(a, b, u):
            return decide(
                1,
                [
                    dict(model=k, contrast="random", edge=e, upper90=u)
                    for k, e in zip(KEYS, [a, b])
                ],
                [],
            )["stop"]

        self.assertTrue(stop(0, 0, 0.03))
        self.assertTrue(stop(-0.005, 0.014, 0.00999))
        self.assertFalse(stop(-0.005, 0.014, 0.01))
        self.assertFalse(stop(0.001, 0.002, 0.003))

    def test_final_conjunction(self):
        rows = [
            dict(
                model=k,
                contrast=c,
                edge=0.01,
                lo=0.001,
                unicode=0.01,
                path=0.01,
                date=-0.004,
            )
            for k in KEYS
            for c in (*CONTROLS, "direct")
        ]
        costs = [
            dict(model=k, policy=c, calls=480, prompts=480, tokens=1234)
            for k in KEYS
            for c in (*CONTROLS, "margin")
        ]
        self.assertFalse(decide(2, rows, costs)["stop"])
        costs[0]["tokens"] += 1
        self.assertTrue(decide(2, rows, costs)["stop"])
        costs[0]["tokens"] -= 1
        rows[1]["lo"] = 0
        self.assertTrue(decide(2, rows, costs)["stop"])

    def test_fixed_sign_uniformization(self):
        import numpy as np

        from delegation.transfer.challenge import control

        # A singleton, tied minimum across signs, and uniform sign respectively.
        signs = np.array([[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], bool)
        picks = np.array([[1, 0, 0, 0], [0.5, 0, 0.5, 0], [0, 1, 0, 0]])
        rates = {(0, n, b): b for n in range(5) for b in (0, 1)}
        same, rare, learned, unique = control(signs, picks, rates)
        np.testing.assert_allclose(same, [[1, 0, 0, 0], [0.25] * 4, [0.25] * 4])
        np.testing.assert_allclose(rare, same)
        np.testing.assert_allclose(
            learned, [[0, 1 / 3, 1 / 3, 1 / 3], [0, 0, 0.5, 0.5], [0.25] * 4]
        )
        np.testing.assert_allclose(unique, [1, 0, 0])

    def test_same_sign_holds_boolean_mass(self):
        from itertools import product

        import numpy as np

        from delegation.transfer.challenge import control

        signs = np.array(list(product([True, False], repeat=4)))
        rates = {(0, n, b): 0 for n in range(5) for b in (0, 1)}
        for w in ([1, 0, 0, 0], [0, 0.5, 0.5, 0], [0.25] * 4):
            pick = np.broadcast_to(w, signs.shape)
            same, _, _, _ = control(signs, pick, rates)
            np.testing.assert_allclose((same * signs).sum(1), (pick * signs).sum(1))
            for s, p in zip(signs, same):
                for b in (True, False):
                    self.assertLessEqual(len(set(p[s == b])), 1)
