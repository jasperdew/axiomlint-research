import unittest
from demo import prioritize

class QueueTest(unittest.TestCase):
    def test_grouping_and_gold_independence(self):
        rows = [dict(task='a', anonymous=4), dict(task='b', anonymous=-2), dict(task='a', anonymous=2)]
        self.assertEqual(list(prioritize(rows)), [-1, 0, 1])
        self.assertEqual(list(prioritize([dict(r, gold=True) for r in rows])), [-1, 0, 1])

    def test_negative_prediction(self):
        self.assertEqual(list(prioritize([dict(task=1, anonymous=n) for n in [-1, -3]])), [1, -1])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            list(prioritize([dict(task=1, anonymous='nan')]))
