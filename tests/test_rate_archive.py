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
        for j, step in enumerate(report.BUDGETS):
            for key, split in out["endpoints"][str(step)].items():
                for i, (original, tuned) in enumerate(zip(base, records)):
                    scores = {r["idea"]: r["endpoints"][j][key]
                              for r in original["runs"] if r["idea"] == report.BASE}
                    scores.update({r["idea"]: r["endpoints"][j][key] for r in tuned["runs"]})
                    a = scores[report.KPA]
                    for m in (report.GATE, report.BASE):
                        b = scores[m]
                        delta = split["kpa_minus_control"][m]["delta"][i]
                        self.assertEqual(delta, a["loss"] - b["loss"])
                        # eval_full_split independently rounds NLL to four
                        # decimals and PPL to three. Bound both rounding errors.
                        lo = math.log((a["ppl"]-.0005)/(b["ppl"]+.0005))-.0001
                        hi = math.log((a["ppl"]+.0005)/(b["ppl"]-.0005))+.0001
                        self.assertLessEqual(lo, delta)
                        self.assertLessEqual(delta, hi)
        records[1]["runs"][0]["lr"] = .001
        with self.assertRaises(ValueError):
            report.summarize(base, records, grid)
