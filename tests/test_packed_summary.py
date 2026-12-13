import copy
import json
import unittest
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_packed import CONFIGS, packed_summary, summarize

ROOT = Path(__file__).resolve().parents[1]/"research/kpa_long"


class PackedSummaryTests(unittest.TestCase):
    def test_archive(self):
        d = summarize(ROOT)
        self.assertEqual(d, json.loads((ROOT/"packed_summary.json").read_text()))
        for name in ("joint", "packed"):
            raw = json.loads((ROOT/f"{name}.json").read_text())
            for e in raw["e2e"]:
                stats = d[name]["e2e"][str(e["length"])]
                for m in stats:
                    self.assertEqual(stats[m]["speedup"],
                                     median(p["reference"]/p[m] for p in e["pairs_ms"]))

    def test_require_gradient_agreement(self):
        d = json.loads((ROOT/"packed.json").read_text())
        for k in d["projection"]:
            d["projection"][k] = [0]*4
        for e in d["e2e"]:
            for stage in ("initial", "updated"):
                e[stage]["packed"] = e[stage]["reference"].copy()
            for pair in e["pairs_ms"]:
                pair["packed"] = pair["reference"]*.9
        self.assertEqual(packed_summary(d)["extra_kernel"], CONFIGS["packed"])
        for mutate in (lambda r: r["projection"]["16_True"].__setitem__(0, 1),
                       lambda r: r["e2e"][1]["updated"]["packed"].update(grad_max_abs=1e-6),
                       lambda r: r["e2e"][0]["initial"]["packed"].update(logit_differences=1)):
            bad = copy.deepcopy(d)
            mutate(bad)
            self.assertIsNone(packed_summary(bad)["extra_kernel"])
        d["e2e"][0]["pairs_ms"].pop()
        with self.assertRaises(ValueError):
            packed_summary(d)
