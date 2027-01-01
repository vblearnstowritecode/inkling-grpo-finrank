"""Verify the original experiment using only the shared score files."""

import csv
import json
import unittest
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
            cls.rows = list(csv.DictReader(f))
        cls.summary = json.loads((ROOT / "summary.json").read_bytes())

    def test_evidence_reward(self):
        self.assertEqual(len(self.rows), 640)
        for row in self.rows:
            opened = set(row["route"])
            required = set(row["required"])
            self.assertLessEqual(len(opened), 5)
            expected = 0
            if row["correct"] == "True" and required <= opened:
                expected = 10 - 2 * len(opened - required)
            self.assertEqual(float(row["reward"]), expected)

    def test_training_bars(self):
        train = [r for r in self.rows if r["stage"] == "train"]
        self.assertEqual(len(self.summary["steps"]), 5)
        for step in self.summary["steps"]:
            first = 30 + 20 * (step["step"] - 1)
            batch = [r for r in train if first <= int(r["i"]) < first + 20]
            self.assertEqual(len(batch), 80)
            self.assertAlmostEqual(mean(float(r["reward"]) for r in batch), step["mean_reward"])

    def test_matched_attempts(self):
        def trials(stage):
            return {(r["id"], r["seed"]): r for r in self.rows if r["stage"] == stage}

        a, b = trials("before"), trials("after")
        self.assertEqual(a.keys(), b.keys())
        self.assertEqual(len(a), 120)
        valid = [k for k in a if a[k]["valid"] == b[k]["valid"] == "True"]
        self.assertEqual(len(valid), 84)
        for group, total, paired in [(a, 71, 68), (b, 80, 65)]:
            self.assertEqual(sum(r["correct"] == "True" for r in group.values()), total)
            self.assertEqual(sum(group[k]["correct"] == "True" for k in valid), paired)
