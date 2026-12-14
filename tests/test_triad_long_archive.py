import copy
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import unittest

import numpy as np

from scripts import summarize_kpa_triad_long as study
from scripts.plot_kpa_triad import render

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_triad"


class ExtendedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = study.load(ROOT)

    def test_starts_and_calibration(self):
        for seed, data in zip(study.SEEDS, self.raw):
            rng = np.random.default_rng(seed*100+1)
            rows = {r["mode"]: r for r in data["runs"]}
            for i in range(1, 2501):
                rng.integers(data["env"]["long_starts"], size=2)
                if i not in (560, 640, 2500):
                    continue
                raw = json.dumps(rng.bit_generator.state, sort_keys=True).encode()
                for r in rows.values():
                    got = {560:r["branch_rng"], 640:r["equal"]["rng"], 2500:r["rng"]}[i]
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), got)
            target = np.asarray(rows["kinetic"]["gain"])
            self.assertEqual(target.shape, (6,12))
            np.testing.assert_allclose(rows["calibrated"]["gain"], target, atol=.003, rtol=0)
            self.assertFalse(np.allclose(rows["gated"]["gain"], target, atol=.003))
            self.assertTrue(np.all(np.asarray(rows["calibrated"]["local_bias"]) < 0))

    def test_contrasts_and_chart(self):
        results = study.summarize(self.raw)
        self.assertEqual(results, json.loads((ROOT/"extended_summary.json").read_text()))
        for i, data in enumerate(self.raw):
            rows = {r["mode"]: r for r in data["runs"]}
            for name, stats in results["contrasts"].items():
                a, b = [rows[k] for k in name.split("-")]
                self.assertAlmostEqual(b["sec"]/a["sec"], stats["speed"]["values"][i])
                for tag, x, y in (("long", a, b), ("short", a["equal"], b["equal"])):
                    delta = mean(math.log(u["ppl"]/v["ppl"]) for u, v in zip(x["holds"], y["holds"]))
                    self.assertAlmostEqual(delta, stats[tag]["delta"][i])
        self.assertEqual(render(ROOT), (ROOT/"comparison.html").read_text())

    def test_rejections(self):
        for mutate in (lambda r: r["gain"][2].pop(), lambda r: r["gain"][1].__setitem__(4, .99),
                       lambda r: r.update(steps=640), lambda r: r.update(shared_sha256="1"*64),
                       lambda r: r["history"].pop(), lambda r: r.update(tok_s=100.)):
            bad = copy.deepcopy(self.raw)
            mutate(next(r for r in bad[0]["runs"] if r["mode"] == "calibrated"))
            with self.assertRaises(ValueError):
                study.summarize(bad)
