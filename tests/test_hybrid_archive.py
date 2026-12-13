import copy
import json
import math
import unittest
from pathlib import Path

from scripts import summarize_kpa_hybrid as h


ROOT = Path(__file__).resolve().parents[1]/"research/kpa_hybrid"


class HybridArchiveTests(unittest.TestCase):
    def test_screen(self):
        data = json.loads((ROOT/"mix8751.json").read_text())
        result = h.choose(data)
        self.assertEqual(result, json.loads((ROOT/"selection.json").read_text()))
        best = {m: min(r["val"]["ppl"] for r in data["runs"] if r["idea"] == m) for m in h.METHODS}
        self.assertAlmostEqual(result["gap"], math.log(min(best[h.LOW], best[h.HIGH])
                                                      / min(best[h.PART], best[h.GATE])))
        self.assertFalse(result["continue"])
        for edit in (lambda d: d["runs"].pop(),
                     lambda d: d["runs"][1].update(layers=[]),
                     lambda d: d["runs"][2].update(hold={}),
                     lambda d: d["runs"][3].update(gate_sha256="a"*64)):
            bad = copy.deepcopy(data)
            edit(bad)
            with self.assertRaises(ValueError):
                h.choose(bad)
