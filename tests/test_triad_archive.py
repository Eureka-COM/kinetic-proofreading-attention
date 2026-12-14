"""Independent checks on the paired data streams, costs, NLL and rendered report."""
import copy
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import unittest

import numpy as np

from scripts import summarize_kpa_triad as study


ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_triad"


class TriadArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = study.load(ROOT)

    def test_streams(self):
        for seed, data in zip(study.SEEDS, self.raw):
            rng = np.random.default_rng(seed*100+1)
            states = {}
            for r in data["runs"]:
                for step, value in ((560, r["branch_rng"]), (640, r["equal"]["rng"]), (r["steps"], r["rng"])):
                    self.assertEqual(states.setdefault(step, value), value)
            for i in range(1, max(states)+1):
                rng.integers(data["env"]["long_starts"], size=2)
                if i in states:
                    raw = json.dumps(rng.bit_generator.state, sort_keys=True).encode()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), states[i])

    def test_measurements(self):
        results = study.summarize(self.raw)
        self.assertEqual(results, json.loads((ROOT/"summary.json").read_text()))
        for i, d in enumerate(self.raw):
            by = {r["mode"]: r for r in d["runs"]}
            for name, stats in results["contrasts"].items():
                left, right = (by[m] for m in name.split("-"))
                for b in ("equal", "timed"):
                    a, c = (r["equal"] if b == "equal" else r for r in (left, right))
                    diff = [math.log(x["ppl"]/y["ppl"]) for x, y in zip(a["holds"], c["holds"])]
                    self.assertAlmostEqual(mean(diff), stats[b]["delta"][i])
                ratio = (left["steps"]*right["sec"])/(right["steps"]*left["sec"])
                self.assertAlmostEqual(ratio, stats["speed"]["values"][i])
            self.assertNotIn("swap_minus_original", results["methods"]["kinetic"])
            kinetic = by["kinetic"]
            ratio = mean(math.log(x["ppl"]/y["ppl"]) for x, y in zip(kinetic["mass"], kinetic["holds"]))
            self.assertAlmostEqual(ratio, results["mass_minus_kinetic"]["delta"][i])

    def test_reject_corruption(self):
        for mutate in (lambda r: r[0]["runs"].reverse(), lambda r: r[0]["runs"][2].update(branch_sec=160),
                       lambda r: r[1]["runs"][0]["equal"].update(rng="0"*64),
                       lambda r: r[0]["runs"][2]["layers"].pop(),
                       lambda r: r[4]["runs"][2]["distant"].pop(),
                       lambda r: r[2]["runs"][0]["equal"]["holds"][0].update(quarter=[5.]*4),
                       lambda r: r[5]["runs"][0]["mass"].pop(),
                       lambda r: r[4]["runs"][2].update(tok_s=1)):
            bad = copy.deepcopy(self.raw)
            mutate(bad)
            with self.assertRaises(ValueError):
                study.summarize(bad)

    def test_speed(self):
        data = json.loads((ROOT/"triadspeed.json").read_text())
        self.assertEqual(set(data["core"]), {"512", "2048", "8192"})
        self.assertEqual(data["tokens"], 16384)
        self.assertEqual(len(data["check"]), 4)
        self.assertTrue(all(0 <= e < .02 for e in data["check"]))
        for row in [*data["core"].values(), data["models"]]:
            for k, vs in row["samples"].items():
                self.assertEqual(len(vs), 2*len(row["samples"]))
                self.assertTrue(all(0 < v < math.inf for v in vs))
                self.assertEqual(median(vs), row["median"][k])
