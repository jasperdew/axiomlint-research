import unittest
from followup.score import prompt, boundary


class Adapter(unittest.TestCase):
    def test_boundary(self):
        def enc(s):
            return [5] + (
                [7] if s.endswith("True") else [8] if s.endswith("False") else []
            )

        self.assertEqual(boundary(enc, "x"), ([5], [7, 8]))
        with self.assertRaises(ValueError):
            boundary(lambda s: list(s), "prefix")
        with self.assertRaises(ValueError):
            boundary(lambda s: [1] if s == "x" else [1, 2], "x")

    def test_controls(self):
        for name in ["llama", "gemma"]:
            for mode in ["base", "reword", "blind"]:
                text = prompt(name, "contract", "f(1)", mode)
                self.assertEqual("contract" in text, mode != "blind")
                self.assertTrue(text.endswith("assert f(1) =="))
