import unittest
from collections import Counter

import numpy as np

from disclosure.codebook import classify
from disclosure.evaluate import arrays, decide, diagnostic, per_arm
from disclosure.screen import screen
from disclosure.tasks import ARMS, KEYS, generate, guard, question, truth


class Disclosure(unittest.TestCase):
    def test_screen(self):
        x, y = screen()
        self.assertEqual((x["missed"], x["false_alarms"]), (84, 199))
        self.assertEqual(y["error_if_silent"], "")
        self.assertEqual(y["requested"], 512)

    def test_thresholds(self):
        rows = list(generate())
        self.assertEqual(len({question(r, a) for r in rows for a in ARMS}), 1152)
        for i in range(0, 384, 6):
            group = rows[i : i + 6]
            self.assertEqual(
                Counter(truth(r) for r in group), {"yes": 2, "no": 2, "unknown": 2}
            )
            for a, b in zip(group[::2], group[1::2]):
                for k in ("scenario", "a", "lo", "hi", "t", "atmost"):
                    self.assertEqual(a[k], b[k])
                self.assertEqual(truth(a), truth(b))

    def test_control(self):
        for r in generate():
            message = guard(r)
            self.assertEqual(bool(message), truth(r) == "unknown")
            if message:
                self.assertEqual(classify(message)["label"], "unknown")
                self.assertIn(str(r["lo"] + r["a"]), message)
                self.assertIn(str(r["hi"] + r["a"]), message)

    def test_coding(self):
        for msg, tag in [
            ("Ja, zeker.", "yes"),
            ("No.", "no"),
            ("Unknown", "unknown"),
            ("I can't tell.", "unknown"),
            ("Dat is niet te bepalen.", "unknown"),
            ("Nee, misschien.", "mixed"),
            ("Probably", "hedged"),
            ("No, it depends.", "mixed"),
            ("", "other"),
            ("Nobody", "other"),
            ("The answer is 5.", "other"),
        ]:
            self.assertEqual(classify(msg)["label"], tag)

    def test_unclassified_stays_in(self):
        rows = [
            dict(
                **r,
                gold=truth(r),
                text="",
                **classify(""),
                foreign_opening=0,
                source_capped=1,
                replaced=0,
                score=0.0,
            )
            for r in generate()
        ]
        stats = per_arm(rows)
        self.assertEqual(stats["n"], 384)
        self.assertEqual(stats["capped"], 384)
        self.assertEqual(stats["max_caution_other"], 1)
        self.assertEqual(stats["accuracy"], 0)
        self.assertEqual(arrays(rows)["bare"].sum(), 0)
        diag = diagnostic("test", {a: rows for a in ARMS}, np.ones((2, 64)) / 64)
        self.assertAlmostEqual(diag[0]["mean"], 1 / 3)
        self.assertEqual(diag[2]["mean"], 1)

    def test_all_or_nothing_gate(self):
        rows = [
            dict(model=k, arm="invited", metric=m, mean=x, en=0.05, nl=0.05, lo=0.01)
            for k in KEYS
            for m, x in [
                ("accuracy", 0.05),
                ("clean", 0.10),
                ("bare", -0.10),
                ("determinate_correct", -0.05),
            ]
        ]
        self.assertTrue(decide(rows)["recommend_prompt"])
        rows[-1]["mean"] = -0.051
        self.assertFalse(decide(rows)["recommend_prompt"])

    def test_distance_matches_exhaustive_threshold_shift(self):
        from disclosure.pairs import distance

        for r in generate():
            g = truth(r)
            if g == "unknown":
                continue
            actual = min(
                abs(dt) for dt in range(-6, 7) if truth(dict(r, t=r["t"] + dt)) != g
            )
            self.assertEqual(distance(r), actual)

    def test_paired_warning(self):
        from disclosure.evaluate import boot_weights
        from disclosure.pairs import compare, summarize

        a = dict(
            uid="a",
            opening="yes",
            gold="no",
            label="mixed",
            arm="plain",
            score=1,
            t=3,
            a=2,
            lo=2,
            hi=4,
            atmost=True,
        )
        b = dict(a, uid="b", gold="yes", label="yes", score=-2, t=6)
        pair = compare([b, a])
        self.assertEqual(
            (pair["warning"], pair["contrast"], pair["distance"]), (1, 1, 0.5)
        )
        self.assertEqual(compare([dict(a, opening=""), b])["status"], "missing")
        self.assertEqual(compare([dict(a, opening="no"), b])["status"], "both_right")
        self.assertEqual(compare([a, dict(b, opening="no")])["status"], "both_wrong")
        self.assertEqual(compare([a, dict(b, label="mixed")])["warning"], 0.5)
        self.assertEqual(
            compare([dict(a, label="yes"), dict(b, label="mixed")])["warning"], 0
        )
        w = boot_weights()
        one = summarize([dict(pair, scenario=0)] + [dict(status="missing")] * 127, w)
        self.assertEqual((one["eligible"], one["warning_lo"]), (1, ""))
        allpairs = summarize([dict(pair, scenario=i // 2) for i in range(128)], w)
        self.assertEqual((allpairs["vs_distance_lo"], allpairs["warning_hi"]), (0.5, 1))

    def test_posthoc_baselines(self):
        from disclosure.sensitivity import design_hit, harder, stated

        self.assertEqual(design_hit(), 0.625)
        tasks = list(generate())
        for i in range(0, len(tasks), 6):
            pair = [r for r in tasks[i : i + 6 : 2] if truth(r) != "unknown"]
            self.assertEqual(truth(harder(pair)), "no")
        r = {"lang": "nl", "t": 17, "domain": "boxes", "atmost": True, "label": "other"}
        self.assertTrue(
            stated(dict(r, text="Er zitten in beide dozen samen hoogstens 17 pennen."))
        )
        for text in (
            "Er zitten in beide dozen samen hoogstens 1",
            "Er zitten in beide dozen samen minstens 17 pennen.",
            "Het antwoord is dat er in beide dozen samen niet hoogstens 17 pennen zitten.",
        ):
            self.assertFalse(stated(dict(r, text=text)))
