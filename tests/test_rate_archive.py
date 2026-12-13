import json
import math
import unittest
from pathlib import Path

from scripts import summarize_kpa_rates as report


class RateArchiveTests(unittest.TestCase):
    def test_three_endpoints(self):
        root = Path(__file__).resolve().parents[1]/"research"
        base = report.load(root/"kpa_long", "long")
        records = report.load(root/"kpa_long", "rates")
        grid = report.grid(root/"kpa_tuned")
        out = report.summarize(base, records, grid)
        self.assertEqual(out, json.loads((root/"kpa_long/rates_summary.json").read_text()))
        for k in out["endpoints"].values():
            for split in k.values():
                ppl = split["ppl"]
                for m in (report.GATE, report.BASE):
                    for i, delta in enumerate(split["kpa_minus_control"][m]["delta"]):
                        self.assertAlmostEqual(delta, math.log(ppl[report.KPA]["values"][i]/ppl[m]["values"][i]))
        records[1]["runs"][0]["lr"] = .001
        with self.assertRaises(ValueError):
            report.summarize(base, records, grid)
