import copy
import json
import math
import unittest
from pathlib import Path
from statistics import mean

from scripts import summarize_kpa_balanced as b


ROOT = Path(__file__).resolve().parents[1]/"research"


class BalancedArchiveTests(unittest.TestCase):
    def setUp(self):
        self.records = b.load(ROOT/"kpa_balanced")
        self.precision = json.loads((ROOT/"kpa_joint_precision/precision.json").read_text())

    def test_metrics(self):
        out = b.summarize(self.records, self.precision)
        self.assertEqual(out, json.loads((ROOT/"kpa_balanced/summary.json").read_text()))
        for pair, row in out["contrasts"].items():
            left, right = pair.split(" - ")
            windows = []
            for i, d in enumerate(self.records):
                by = {r["tag"]: r["holds"] for r in d["runs"]}
                diff = [math.log(a["ppl"]/c["ppl"]) for a,c in zip(by[left], by[right])]
                windows.append(diff)
                self.assertAlmostEqual(row["hold"]["delta"][i], mean(diff))
            for j, d in enumerate(zip(*windows)):
                self.assertAlmostEqual(mean(d), row["span_delta"][j])
            self.assertEqual(row["span_wins"], sum(mean(d)<0 for d in zip(*windows)))

    def test_invalid(self):
        for mutate in (lambda d: d.pop(), lambda d: d[1]["runs"].reverse(),
                       lambda d: d[2]["env"]["spans"][3].reverse(),
                       lambda d: d[3]["runs"][0]["holds"].pop(),
                       lambda d: d[0]["runs"][0].update(lr=.0015),
                       lambda d: d[3]["runs"][1]["kernel"].update(dot_prec="bf16"),
                       lambda d: d[2]["runs"][0].update(sec=1499.)):
            bad = copy.deepcopy(self.records)
            mutate(bad)
            with self.assertRaises(ValueError):
                b.summarize(bad, self.precision)

    def test_large_batch(self):
        runs = b.load(ROOT/"kpa_balanced", "batch")
        out = b.summarize(runs, self.precision, True)
        self.assertEqual(out, json.loads((ROOT/"kpa_balanced/batch_summary.json").read_text()))
        self.assertEqual(set(out["methods"]), {b.LOW, b.BASE})
        for i, (large, small) in enumerate(zip(runs, self.records)):
            self.assertEqual(large["env"], dict(small["env"], microbatch=32))
            small_by = {r["tag"]:r for r in small["runs"]}
            for r in large["runs"]:
                self.assertEqual(r["shared_sha256"], small_by[r["tag"]]["shared_sha256"])
            scores = {r["tag"]:mean(math.log(x["ppl"]) for x in r["holds"]) for r in large["runs"]}
            self.assertAlmostEqual(scores[b.LOW]-scores[b.BASE],
                                   out["contrasts"][f"{b.LOW} - {b.BASE}"]["hold"]["delta"][i])
        with self.assertRaises(ValueError):
            b.summarize(runs, self.precision)
