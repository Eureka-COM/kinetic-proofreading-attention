import copy
import json
import unittest
from pathlib import Path

from scripts.summarize_kpa_budget import KPA, summarize, validate


class BudgetResultsTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1] / "research" / "kpa_budget"

    def test_summary_is_reproducible(self):
        report = summarize(self.root)
        self.assertEqual(report, json.loads((self.root / "summary.json").read_text()))
        self.assertEqual(len(report["effects"]), 11)
        self.assertEqual(len(report["kpa_minus_control"]), 3)
        fixed = report["effects"]["KPA-PROOF-FIXED - KPA-DOT-FIXED"]
        dyn = report["effects"][f"{KPA} - KPA-DOT-MASS"]
        self.assertAlmostEqual(dyn["mean"] - fixed["mean"],
                               report["effects"]["routing × dynamic versus fixed"]["mean"])

    def test_detects_changed_protocol(self):
        d = json.loads((self.root / "seed42.json").read_text())
        for corrupt in (
            lambda r: r["search"].pop(),
            lambda r: r["search"][0].update(test={"ppl": 1}),
            lambda r: r["factors"][1].update(shared_sha256="x"),
            lambda r: r["factors"].pop(),
            lambda r: r["tuning"]["256"]["check"].pop(),
            lambda r: r["tuning"]["2048"].update(winner="other"),
            lambda r: r["final"][0].update(lr=.08),
            lambda r: r["final"][0].update(sec=500),
            lambda r: r["final"][0]["test"].update(tokens=0),
            lambda r: r["final"][0]["test"].update(ppl=1),
        ):
            with self.subTest(corrupt=corrupt):
                trial = copy.deepcopy(d)
                corrupt(trial)
                with self.assertRaises(ValueError):
                    validate(trial, 42)
