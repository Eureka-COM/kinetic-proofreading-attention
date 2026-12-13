import copy
import json
import unittest
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_dkv import BASE, load, summarize

ROOT = Path(__file__).resolve().parents[1]/"research"


class KernelSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load(ROOT/"kpa_long")

    def test_archive(self):
        actual = summarize(*self.records)
        self.assertEqual(actual, json.loads((ROOT/"kpa_long/kernel_summary.json").read_text()))
        self.assertEqual(actual["kernel"], json.loads((ROOT/"kpa_tuned/kernel.json").read_text()))
        self.assertEqual(actual["kernel"], dict(BASE, direct=False))
        for i, name in enumerate(("first", "second")):
            for item in self.records[i]["e2e"]:
                pairs = item["pairs_ms"]
                speedup = median(x["reference"]/x["candidate"] for x in pairs)
                self.assertEqual(actual[name][str(item["length"])]["candidate_vs_reference"]["speedup"], speedup)

    def test_rules(self):
        a, b = copy.deepcopy(self.records)
        for d in (a, b):
            for x in d["e2e"][0]["pairs_ms"]:
                x["reference"], x["candidate"] = 220, 210
                if d is b:
                    x["direct"] = 200
        chosen = summarize(a, b)["kernel"]
        self.assertEqual(chosen, dict(a["configs"]["candidate"], direct=False))
        for k in b["direct"]:
            b["direct"][k] = b["direct"]["ieee_torch.float32"]
        self.assertTrue(summarize(a, b)["kernel"]["direct"])
        for x in a["e2e"][0]["pairs_ms"]:
            x["reference"] = 210
        self.assertEqual(summarize(a, b)["kernel"], dict(BASE, direct=False))

    def test_corruptions(self):
        for mutate in (lambda a,b: a["screen"].pop(), lambda a,b: b["e2e"][1]["pairs_ms"].pop(),
                       lambda a,b: a["candidate"]["tf32"].pop("dq0"),
                       lambda a,b: a["configs"].update(candidate=BASE),
                       lambda a,b: b["direct"].pop("ieee_torch.bfloat16")):
            a, b = copy.deepcopy(self.records)
            mutate(a, b)
            with self.assertRaises(ValueError):
                summarize(a, b)
