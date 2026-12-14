import copy
import json
import math
from statistics import mean
import unittest

from scripts import summarize_kpa_lowrate as low
from scripts import summarize_kpa_bias as study
from scripts.plot_kpa_bias import render


class LowRateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.first = low.load()

    def test_paired_metrics(self):
        result = low.summarize(self.raw, self.first)
        self.assertEqual(result, json.loads((study.ROOT/"low_summary.json").read_text()))
        for i, (new, original) in enumerate(zip(self.raw, self.first)):
            by = {r["mode"]: r for r in new["runs"]}
            base = {r["mode"]: r for r in original["runs"]}
            for key, item in result["pairs"].items():
                a, b = (by[m] for m in key.split("-"))
                self.assertAlmostEqual(item["speed"]["values"][i], b["sec"]/a["sec"])
                self.check_metrics(item, a, b, i)
            for key, item in result["low_minus_first"].items():
                self.check_metrics(item, by[key], base[key], i)

    def check_metrics(self, item, a, b, i):
        for k in ("short", "long", "extra"):
            if k == "extra" and i < 3:
                continue
            field = "extra" if k == "extra" else "holds"
            left, right = [(r["equal"] if k == "short" else r)[field] for r in (a, b)]
            d = mean(math.log(x["ppl"]/y["ppl"]) for x, y in zip(left, right))
            self.assertAlmostEqual(d, item[k]["delta"][i-3 if k == "extra" else i])

    def test_chart(self):
        self.assertEqual(render(study.summarize(*study.load()), low.summarize(self.raw, self.first)),
                         (study.ROOT/"comparison.html").read_text())

    def test_mismatch(self):
        for change in (lambda r: r.update(lr=.001), lambda r: r.update(model_sha256="f"*64),
                       lambda r: r["calibration"]["starts"].reverse(),
                       lambda r: r["equal"].update(rng="a"*64)):
            d = copy.deepcopy(self.raw[0])
            change(next(r for r in d["runs"] if r["mode"] == "calibrated"))
            with self.assertRaises(ValueError):
                low.validate(d, self.first[0], study.SEEDS[0])
