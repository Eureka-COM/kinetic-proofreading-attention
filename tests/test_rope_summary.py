import copy
import json
import unittest
from pathlib import Path

from scripts.summarize_kpa_rope import controls, load, summarize


class RopeArchiveTests(unittest.TestCase):
    def test_archive(self):
        root = Path(__file__).resolve().parents[1]/"research"
        long = load(root/"kpa_long")
        extra = controls(root/"kpa_rope")
        d = summarize(long, extra)
        self.assertEqual(d, json.loads((root/"kpa_rope/summary.json").read_text()))
        for p in d["endpoints"].values():
            raw = p["hold_nll"]
            for m, e in raw["interaction"].items():
                self.assertAlmostEqual(e["mean"], raw["within"]["64"][m]["mean"]-
                                       raw["within"]["16"][m]["mean"])
        for change in (lambda r: r["target"][3].__setitem__(2, 1.),
                       lambda r: r["runs"][0].update(gate_sha256="x"*64),
                       lambda r: r["runs"][0]["endpoints"].pop(),
                       lambda r: r["runs"][1].update(shared_sha256="x"*64),
                       lambda r: r["env"].update(train_n=1)):
            bad = copy.deepcopy(extra)
            change(bad[0])
            with self.assertRaises(ValueError):
                summarize(long, bad)
