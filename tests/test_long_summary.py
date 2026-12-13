import copy
import json
import math
import unittest
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_long import (BUDGETS, KPA, METHODS,
                                        load, summarize)

ROOT = Path(__file__).resolve().parents[1] / "research" / "kpa_long"


class LongSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load(ROOT)

    def test_archive(self):
        report = summarize(self.data)
        self.assertEqual(report, json.loads((ROOT/"summary.json").read_text()))
        for i, d in enumerate(self.data):
            group = {r["idea"]: r for r in d["runs"]}
            for j, steps in enumerate(BUDGETS):
                result = report["endpoints"][str(steps)]
                rows = {m: group[m]["endpoints"][j] for m in METHODS}
                for m in METHODS:
                    metrics = result["methods"][m]
                    self.assertEqual(metrics["hold"]["values"][i], rows[m]["hold"]["ppl"])
                    self.assertAlmostEqual(metrics["seconds"]["values"][i]*metrics["tok_s"]["values"][i],
                                           steps*16384)
                    if m != KPA:
                        delta = result["hold_nll"][m]["delta"][i]
                        self.assertAlmostEqual(delta, math.log(rows[KPA]["hold"]["ppl"]/rows[m]["hold"]["ppl"]),
                                               delta=.0002)
                    tail = mean(rows[m]["context"]["2048"]["quarter_nll"][1:])
                    self.assertAlmostEqual(math.log(metrics["tail"]["2048"]["values"][i]), tail)

    def test_reject_corruptions(self):
        for change in (lambda d: d["runs"].pop(), lambda d: d["profile"]["events_ms"]["dq"].pop(),
                       lambda d: d["env"].update(hold_sha256="0"*64),
                       lambda d: d["runs"][0]["curve"].pop(),
                       lambda d: d["runs"][0]["wall"].pop(),
                       lambda d: d["runs"][0].update(shared_sha256="f"*64),
                       lambda d: d["runs"][0]["endpoints"][1].update(tokens=123),
                       lambda d: d["runs"][0]["endpoints"][0]["context"]["512"].update(n=512),
                       lambda d: d["runs"][1].update(gate_sha256="f"*64),
                       lambda d: d["runs"][3]["gate"]["gain"][0].__setitem__(0, .9)):
            bad = copy.deepcopy(self.data)
            change(bad[0])
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_priority_requires_all_seeds(self):
        data = copy.deepcopy(self.data)
        def set_kpa(d, nll):
            p = next(r for r in d["runs"] if r["idea"] == KPA)["endpoints"][-1]
            p["hold"].update(loss=nll, ppl=math.exp(nll))
            for ctx in p["context"].values():
                ctx["quarter_nll"] = [nll]*4
        for d in data:
            set_kpa(d, 1.)
        self.assertTrue(summarize(data)["prioritize_kernel"])
        for method in METHODS[1:]:
            row = next(r for r in data[0]["runs"] if r["idea"] == method)
            set_kpa(data[0], row["endpoints"][-1]["hold"]["loss"])
            self.assertFalse(summarize(data)["prioritize_kernel"])
