import copy
import json
import unittest
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_joint_precision import summarize


ROOT = Path(__file__).resolve().parents[1]/"research/kpa_joint_precision"


class PrecisionArchiveTests(unittest.TestCase):
    def test_selection(self):
        d = json.loads((ROOT/"precision.json").read_text())
        result = summarize(d)
        self.assertEqual(result, json.loads((ROOT/"summary.json").read_text()))
        for t, row in result["methods"].items():
            for r in d["models"]:
                ratios = [p["combined"]/p[t] for p in r["pairs"]]
                self.assertEqual(row["trials"][str(r["length"])]["speedup"], median(ratios))
        for damage in (lambda x: x["models"].pop(), lambda x: x["models"][0]["pairs"].pop(),
                       lambda x: x["checks"]["bf16"].pop("137_False"),
                       lambda x: x["configs"]["both"].update(variant="reuse")):
            bad = copy.deepcopy(d)
            damage(bad)
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_fast_but_inaccurate(self):
        d = json.loads((ROOT/"precision.json").read_text())
        for p in d["models"][0]["pairs"]:
            p["bf16"] = p["combined"]*.5
        d["models"][1]["updated"]["bf16"]["grad_relative_l2"] = .031
        self.assertFalse(summarize(d)["methods"]["bf16"]["pass_screen"])
