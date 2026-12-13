import json
import unittest
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_graph import summarize


class GraphArchiveTests(unittest.TestCase):
    def test_replay(self):
        root = Path(__file__).resolve().parents[1]/"research/kpa_long"
        data = json.loads((root/"graph.json").read_text())
        result = summarize(data)
        self.assertEqual(result, json.loads((root/"graph_summary.json").read_text()))
        for length, rows in result.items():
            for key, row in rows.items():
                ratios = [p["eager"]/p["graph"] for r in data["runs"]
                          if r["tag"] == key and str(r["length"]) == length for p in r["pairs"]]
                self.assertEqual(len(ratios), 16)
                self.assertEqual(median(ratios), row["speedup"])
                self.assertEqual(row["errors"]["loss_max"], 0)
            for tag in ("reference", "packed"):
                self.assertEqual(rows[tag]["errors"]["grad_max"], 0)
        data["runs"][0]["pairs"].pop()
        with self.assertRaises(ValueError):
            summarize(data)
