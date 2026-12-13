import json
import unittest
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_microbatch import summarize


class MicrobatchTests(unittest.TestCase):
    def test_timings(self):
        root = Path(__file__).resolve().parents[1]/"research/kpa_joint_precision"
        d = json.loads((root/"microbatch.json").read_text())
        result = summarize(d)
        self.assertEqual(result, json.loads((root/"microbatch_summary.json").read_text()))
        for tag, rows in result.items():
            self.assertEqual(rows["8"]["speedup"], 1.)
            for n, row in rows.items():
                times = [p[n] for r in d["runs"] if r["tag"] == tag for p in r["pairs"]]
                self.assertEqual(len(times), 16)
                self.assertAlmostEqual(row["tok_s"], 16384/(median(times)*.001))
        d["runs"][1]["pairs"].pop()
        with self.assertRaises(ValueError):
            summarize(d)
