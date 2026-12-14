import copy
import json
import math
from pathlib import Path
from statistics import mean
import unittest

from scripts import summarize_kpa_disjoint as study

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_triad"


class DisjointArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = study.load(ROOT)
        cls.references = study.main.load(ROOT)

    def test_pairs_and_donors(self):
        table = [study.order(s) for s in study.SEEDS]
        for row in [*table, *zip(*table)]:
            self.assertEqual(set(row), set(study.MODES))
        for d in self.raw:
            spans = d["env"]["spans"]
            for i, (start, stop) in enumerate(spans):
                j = (i+8) % 16
                self.assertEqual((j+8) % 16, i)
                a, b = spans[j]
                self.assertTrue(b < start or a > stop)
                self.assertGreater(abs(a-start), 58_000_000)
            self.assertEqual({r["donor_offset"] for r in d["runs"]}, {8})
            self.assertEqual(len({r["rng"] for r in d["runs"]}), 1)

    def test_measurements(self):
        summary = study.summarize(self.raw, self.references)
        self.assertEqual(summary, json.loads((ROOT/"disjoint_summary.json").read_text()))
        for i, d in enumerate(self.raw):
            by = {r["mode"]: r for r in d["runs"]}
            for m, r in by.items():
                stats = summary["methods"][m]
                gap = mean(x["swapped"]-x["original"] for x in r["distant"])
                self.assertAlmostEqual(gap, stats["swapped_minus_original"]["delta"][i])
                if m in ("kinetic", "mass"):
                    change = mean(math.log(a["ppl"]/b["ppl"]) for a, b in zip(r["replace"], r["holds"]))
                    self.assertAlmostEqual(change, stats["frozen_change"]["delta"][i])
            for key, stats in summary["contrasts"].items():
                a, b = (by[m] for m in key.split("-"))
                raw = [math.log(x["ppl"]/y["ppl"]) for x, y in zip(a["holds"], b["holds"])]
                self.assertAlmostEqual(mean(raw), stats["delta"][i])
                self.assertAlmostEqual(b["sec"]/a["sec"], stats["speed"]["values"][i])

    def test_reject_corruption(self):
        for mutate in (lambda row: row.update(rng="0"*64), lambda row: row.update(donor_offset=1),
                       lambda row: row["replace"].pop(), lambda row: row.update(tok_s=0),
                       lambda row: row["distant"][0].update(tokens=512), lambda row: row["layers"].pop()):
            bad = copy.deepcopy(self.raw)
            mutate(next(r for r in bad[0]["runs"] if r["mode"] == "mass"))
            with self.assertRaises(ValueError):
                study.summarize(bad, self.references)
