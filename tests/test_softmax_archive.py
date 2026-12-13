import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import summarize_kpa_softmax as report


ROOT = Path(__file__).resolve().parents[1]/"research/kpa_tuned"


class SoftmaxTests(unittest.TestCase):
    def test_rates(self):
        result = report.compare(ROOT)
        self.assertEqual(result, json.loads((ROOT/"softmax.json").read_text()))
        for split in ("hold", "val"):
            d = result[split]
            for key, row in d["contrasts"].items():
                x, y = key.split(" - ")
                for i, delta in enumerate(row["delta"]):
                    self.assertAlmostEqual(delta, math.log(d["ppl"][x]["values"][i]/d["ppl"][y]["values"][i]))
        soft = report.equal(ROOT, "soft")
        soft[0]["runs"][0]["rng_end"] = "0"*64
        with patch.object(report, "equal", side_effect=[report.equal(ROOT), report.equal(ROOT, "common"), soft]):
            with self.assertRaises(ValueError):
                report.compare(ROOT)
