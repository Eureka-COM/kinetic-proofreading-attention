import json
import unittest
from pathlib import Path

from scripts.summarize_kpa_prefill import summarize


class PrefillTests(unittest.TestCase):
    def test_archive(self):
        root = Path(__file__).resolve().parents[1]/"research/kpa_long"
        d = json.loads((root/"prefill.json").read_text())
        self.assertEqual(summarize(d), json.loads((root/"prefill_summary.json").read_text()))
        d["runs"][-1]["max_abs"][1] = 1e-9
        with self.assertRaises(ValueError):
            summarize(d)
