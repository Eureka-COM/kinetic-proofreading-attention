import json
import math
import unittest
from pathlib import Path
from statistics import mean

from scripts import summarize_kpa_transfer as fidelity
from scripts import summarize_kpa_tuned as report

ROOT = Path(__file__).resolve().parents[1]/"research/kpa_tuned"


def get(name):
    return json.loads((ROOT/f"{name}.json").read_text())


class ArchiveTests(unittest.TestCase):
    def test_grid_archive(self):
        ds = report.grid(ROOT)
        result = report.select(ds)
        self.assertEqual(result, get("selection"))
        for m in report.METHODS:
            choices = {}
            for d in ds:
                rows = [math.log(r["val"]["ppl"]) for r in d["runs"] if r["idea"] == m]
                self.assertEqual(len(rows), 2)
                choices[d["env"]["lr"]] = mean(rows)
            self.assertEqual(result["rates"][m], min(choices, key=choices.get))

    def test_transfer_archive(self):
        result = fidelity.transfer(report.grid(ROOT), get("transfer"))
        self.assertEqual(result, get("fidelity"))
        self.assertEqual(result["exploratory_kernel"], get("exploratory_kernel"))
        for r in result["trials"]:
            self.assertAlmostEqual(math.log(r["ppl"]/r["ref_ppl"]), r["nll_delta"])
