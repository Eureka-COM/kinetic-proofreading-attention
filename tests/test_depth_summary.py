import copy
import json
import math
import unittest
from pathlib import Path

from scripts.summarize_kpa_depth import NORM, archive, extension, kernel, load, summarize


ROOT = Path(__file__).resolve().parents[1] / "research" / "kpa_depth"


class DepthSummaryTests(unittest.TestCase):
    def test_archive(self):
        report = archive(ROOT)
        self.assertEqual(json.loads((ROOT/"summary.json").read_text()), report)
        ctx = report["methods"][NORM]["context"]
        for i, (a, b) in enumerate(zip(ctx["ppl"]["512"]["values"], ctx["ppl"]["2048"]["values"])):
            self.assertAlmostEqual(math.log(b/a), ctx["nll_change"]["delta"][i])
            self.assertAlmostEqual(sum(q["delta"][i] for q in ctx["quarters"][1:])/3,
                                   ctx["nll_change"]["delta"][i])

    def test_reject_corruption(self):
        original = load(ROOT)
        for alter in (lambda d: d.pop(),
                      lambda d: d[0]["runs"].pop(),
                      lambda d: d[1]["env"]["sha256"].update(train="0"*64),
                      lambda d: d[0]["runs"][0].update(tokens=2**23),
                      lambda d: d[0]["runs"][0].update(shared_sha256="a"*64),
                      lambda d: d[0]["runs"][0]["curve"].pop(),
                      lambda d: d[0]["runs"][0]["probe"]["scores"].pop("late"),
                      lambda d: d[0]["runs"][0]["context"]["2048"].update(n=0),
                      lambda d: d[0]["runs"][0]["context"]["512"]["quarter_nll"].__setitem__(0, 9.)):
            d = copy.deepcopy(original)
            alter(d)
            with self.assertRaises(ValueError):
                summarize(d)
        t = json.loads((ROOT/"tangent.json").read_text())
        t["timing"][1]["tok_s"]["fused"] *= 2
        with self.assertRaises(ValueError):
            kernel(t)
        d = json.loads((ROOT/"context.json").read_text())
        d["runs"][0]["val"].pop("cap")
        with self.assertRaises(ValueError):
            extension(d, original[0]["env"]["sha256"])
