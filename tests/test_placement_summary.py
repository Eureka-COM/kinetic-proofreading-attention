import copy
import json
import math
import unittest
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_placement import BOTH, FULL, PART, TOP, load, summarize


ROOT = Path(__file__).resolve().parents[1] / "research" / "kpa_placement"


class PlacementSummaryTests(unittest.TestCase):
    def test_archive(self):
        data = load(ROOT)
        report = summarize(data)
        self.assertEqual(report, json.loads((ROOT/"summary.json").read_text()))
        for i, group in enumerate(data):
            r = {row["idea"]: row for row in group["runs"]}
            def loss(tag):
                return mean(r[tag]["context"]["plain"]["quarter_nll"][1:])
            interaction = loss(BOTH)-loss(FULL)-loss(TOP)+loss(PART)
            self.assertAlmostEqual(report["nll_effects"]["plain"]["interaction"]["delta"][i], interaction)
            for tag in r:
                out = report["methods"][tag]
                self.assertAlmostEqual(out["tail_ppl"]["plain"]["values"][i], math.exp(loss(tag)))
                elapsed = r[tag]["sec"] - r[tag]["curve"][0]["sec"]
                self.assertAlmostEqual(out["steady_tok_s"]["values"][i]*elapsed, 2304*16384)
                for key, quarters in out["quarter_effects"].items():
                    self.assertAlmostEqual(mean(q["delta"][i] for q in quarters[1:]),
                                           out["read_effects"][key]["paired"]["delta"][i])
                diff = out["read_effects"]["first_vs_second"]["paired"]["delta"][i]
                self.assertAlmostEqual(diff, math.log(out["tail_ppl"]["first"]["values"][i]
                                                      /out["tail_ppl"]["second"]["values"][i]))

    def test_corruptions(self):
        data = load(ROOT)
        for change in (lambda r: r.pop(),
                       lambda r: r[0].update(shared_sha256="0"*64),
                       lambda r: r[0]["fused_layers"].pop(),
                       lambda r: r[0].update(rotary_dims=[16]*12),
                       lambda r: r[1].update(tokens=1),
                       lambda r: r[0]["context"].pop("second"),
                       lambda r: r[0]["context"]["plain"]["tail_nll"].pop(),
                       lambda r: r[0]["context"]["window"].update(tail_nll=[3.]*138),
                       lambda r: r[0]["curve"].pop()):
            copy_data = copy.deepcopy(data)
            change(copy_data[0]["runs"])
            with self.assertRaises(ValueError):
                summarize(copy_data)
