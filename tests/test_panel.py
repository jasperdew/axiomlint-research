"""Recompute the primary endpoint independently with rationals and stable grouping."""

import csv
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import unittest

P = Path(__file__).resolve().parents[1] / "followup"


def read(name):
    with (P / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class ExternalPanel(unittest.TestCase):
    def test_manifest(self):
        seen = set()
        for split in ["dev", "validation"]:
            d = read(split)
            s = read(split + "_sources")
            self.assertEqual(len(d), sum(int(r["retained"]) for r in s))
            for r in s:
                self.assertEqual(
                    int(r["boolean"]),
                    sum(
                        int(r.get(c, 0))
                        for c in ["filtered", "duplicates", "capped", "retained"]
                    ),
                )
            for r in d:
                self.assertNotIn(r["fingerprint"], seen)
                seen.add(r["fingerprint"])

    def test_pairing(self):
        d = read("validation")
        for m in ["llama", "gemma"]:
            scores = {
                r["fingerprint"]: Fraction(r["base"]) for r in read("validation_" + m)
            }
            rows = defaultdict(list)
            for r in d:
                rows[r["project"]].append(
                    (r["task"], scores[r["fingerprint"]], int(r["gold"]))
                )
            actual = {
                r["project"]: r for r in read("validation_projects") if r["model"] == m
            }
            self.assertEqual(
                set(actual), {key for key, v in rows.items() if len(v) >= 4}
            )
            for project, record in actual.items():
                group = rows[project]
                n = len(group) // 4
                for rule in ["signed", "local", "raw"]:
                    ranked = []
                    for task, s, y in group:
                        g = [a for b, a, _ in group if b == task]
                        value = -abs(s)
                        if len(g) > 1 and rule == "signed":
                            value += (1 if s > 0 else -1) * sum(g) / len(g)
                        if len(g) > 1 and rule == "local":
                            value += sum(map(abs, g)) / len(g)
                        ranked.append((value, int((s > 0) != y)))
                    cutoff = sorted(ranked, reverse=True)[n - 1][0]
                    ties = [y for a, y in ranked if a == cutoff]
                    above = [y for a, y in ranked if a > cutoff]
                    hits = sum(above) + Fraction(
                        sum(ties) * (n - len(above)), len(ties)
                    )
                    self.assertAlmostEqual(
                        float(hits / n), float(record[rule]), places=8
                    )


class Tool(unittest.TestCase):
    def test_blind_plan(self):
        from followup.queue_cli import plan

        a = read("example")
        b = [dict(r, gold="irrelevant") for r in a]
        out, ceiling = plan(a, 2, audit=2, seed=8)
        self.assertEqual((out, ceiling), plan(b, 2, audit=2, seed=8))
        self.assertEqual(sum(r["action"] == "audit" for r in out), 2)
        self.assertEqual(sum(r["action"] == "review" for r in out), 2)
        self.assertEqual(sum(r["signed_weight"] for r in out), 2)
        self.assertNotIn("gold", out[0])
        with self.assertRaises(ValueError):
            plan(a + a, 2)
