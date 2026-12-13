import copy
import json
import math
import unittest
from pathlib import Path

from scripts.summarize_kpa_far import FAR, MASS, DOT, NEAR, archive, check_pairs, summarize


ROOT = Path(__file__).resolve().parents[1]/"research/kpa_far"


class FarSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT/"far.json").read_text())

    def test_reproduce(self):
        report = archive(ROOT)
        self.assertEqual(report, json.loads((ROOT/"summary.json").read_text()))
        def tail(m):
            return report["methods"][m]["modes"]["native"]["lm"]["1024"]["tail_ppl"]["values"]
        for i, (x, y) in enumerate(zip(tail(FAR), tail(NEAR))):
            self.assertAlmostEqual(math.log(x/y), report["far_minus_control_nll"][NEAR]["delta"][i])

    def test_priority_requires_all_controls_and_interventions(self):
        d = copy.deepcopy(self.data)
        def set_tail(row, mode, value):
            score = row["eval"][mode]["1024"]
            score["blocks"] = [value]*256
            score["quarter_nll"][1:] = [value]*3
            score["ppl"] = math.exp(sum(score["quarter_nll"])/4)
        for row in d["runs"]:
            if row["idea"] == FAR:
                set_tail(row, "native", 2.)
        self.assertTrue(summarize(d)["prioritize_far"])
        for tag, mode in ((NEAR, "native"), (MASS, "native"), (DOT, "native"),
                          (FAR, "uniform"), (FAR, "off")):
            changed = copy.deepcopy(d)
            set_tail(next(r for r in changed["runs"] if r["idea"] == tag), mode, 2.)
            self.assertFalse(summarize(changed)["prioritize_far"])

    def test_corruption(self):
        for corrupt in (lambda d: d["runs"].pop(),
                        lambda d: d["runs"][0]["eval"].pop("off"),
                        lambda d: d["env"].update(hold_n=1024),
                        lambda d: d["runs"][1]["recall"]["eval"]["native"]["128"].update(changed=7),
                        lambda d: d["runs"][0]["eval"]["uniform"]["1024"]["blocks"].pop(),
                        lambda d: d["runs"][1].update(shared_sha256="0"*64),
                        lambda d: d["runs"][1]["recall"].update(shared_sha256="0"*64),
                        lambda d: d["runs"][0].update(steps=1),
                        lambda d: d["parity"].pop("mass_tf32")):
            bad = copy.deepcopy(self.data)
            corrupt(bad)
            with self.assertRaises(ValueError):
                summarize(bad)
        pairs = json.loads((ROOT/"pairs.json").read_text())
        pairs["runs"][1]["eval"]["native"]["24"].update(changed=1)
        with self.assertRaises(ValueError):
            check_pairs(pairs)
