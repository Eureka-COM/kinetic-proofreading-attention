import hashlib
import itertools
import json
import tempfile
import unittest

import numpy as np
import torch

from lab.kpa_controls import flux_terms
from scripts import kpa_screen as s
from scripts import kpa_screen_followup as f
from scripts import kpa_screen_noise as noise
from scripts.bench_kpa_screen import Bank, build, SOURCE
from scripts.plot_kpa_screen import render


class ScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.fn = build(cls.dir.name)
        rng = np.random.default_rng(103)
        cls.q = 4*s.unit(rng.normal(size=(19, 4, 16)))
        k = 4*s.unit(rng.normal(size=(73, 4, 16)))
        k[:19] = cls.q
        k[19:38] = -cls.q
        cls.bank = k, rng.normal(size=(73, 10))

    def test_original_formula(self):
        k, v = self.bank
        dot = torch.from_numpy((self.q[:, None]*k).sum(-1))
        dist = torch.from_numpy(((self.q[:, None]-k)**2).mean(-1)[..., 1:])
        u, load = flux_terms(dot/4, dist, s.G0, s.G1)
        sim = s.similarities(self.q, k)
        for c in [-2., .35, .7]:
            mask = dot[..., 0] >= c*16
            weights = u[..., 0]*mask/(1+(load[..., 0]*mask).sum(-1, keepdim=True))
            actual = s.reference(sim, v, ("kpa", c, 1))
            np.testing.assert_allclose(actual, weights.numpy() @ v, atol=1e-12)
        plain = (dot.sum(-1)/8).softmax(-1).numpy() @ v
        np.testing.assert_allclose(s.reference(sim, v, ("dot", -2, 1)), plain, atol=1e-12)

    def test_compiled_all_settings(self):
        data = Bank(self.fn, self.q, self.bank)
        configs = dict(enumerate(f.grid()))
        expected, _ = f.predict(self.q, self.bank, configs)
        for name, cfg in configs.items():
            self.fn(*data.args(cfg))
            np.testing.assert_allclose(data.y, expected[name], atol=1e-5, rtol=1e-5, err_msg=str(cfg))

    def test_no_keys_and_mass(self):
        bank = self.bank[0][:1], np.ones((1, 10))
        data = Bank(self.fn, self.q, bank)
        for method in ("screen_kpa", "screen_power", "screen_min", "screen_dot"):
            self.fn(*data.args((method, .8, 4)))
            np.testing.assert_array_equal(data.y[1:], 0.)
            self.assertTrue(np.all(s.classify(data.y[1:]) == -1))
        bank = self.bank[0], np.ones((len(self.bank[0]), 10))
        data = Bank(self.fn, self.q, bank)
        for c in [-2., .35]:
            prefix = "" if c < 0 else "screen_"
            self.fn(*data.args((prefix+"kpa", c, 1)))
            ref = data.y.copy()
            for t in s.TEMPS:
                self.fn(*data.args((prefix+"power", c, t)))
                np.testing.assert_allclose(data.y, ref, atol=1e-6)

    def test_generator(self):
        a, b = [f.synthetic(52001, ordinary=x) for x in (False, True)]
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1][1], b[1][1])
        np.testing.assert_array_equal(a[1][0][:, 0], b[1][0][:, 0])
        for q, (k, _), _ in (a, b, noise.noisy(53001)):
            np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 4.)
            np.testing.assert_allclose(np.linalg.norm(k, axis=-1), 4.)
        self.assertFalse(set(noise.SEEDS) & set(f.SEEDS))

    def test_selection_and_pairs(self):
        data = json.loads((noise.ROOT/"followup.json").read_text())
        original = json.loads((noise.ROOT/"quality.json").read_text())
        for name, block in data.items():
            counts = {tuple(r["config"]): r["correct"] for r in block["validation"]}
            self.assertEqual(block["selected"], json.loads(json.dumps(f.choose(counts)["selected"])))
            if name != "synthetic":
                for c in original[name]["grid"]:
                    self.assertEqual(counts[tuple(c["config"])], c["correct"])
                for split, m in itertools.product(("new", "official"), ("dot", "kpa", "screen_kpa", "screen_dot")):
                    self.assertEqual(original[name][split][m]["correct"], block[split][m]["correct"])
        for results in (data["synthetic"]["contrast"], data["synthetic"]["ordinary"],
                        json.loads((noise.ROOT/"noise.json").read_text())):
            for m, totals in results["totals"].items():
                for metric, value in totals.items():
                    self.assertEqual(value, sum(row[m][metric] for row in results["rows"]))
                for row in results["rows"]:
                    pair = row[m]["dot"]
                    self.assertEqual(pair["wins"]-pair["losses"], row[m]["correct"]-row["dot"]["correct"])

    def test_timings_and_predictions(self):
        timing = json.loads((noise.ROOT/"bench.json").read_text())
        self.assertEqual(timing["source_sha256"], hashlib.sha256(SOURCE.read_bytes()).hexdigest())
        for task, block in timing["results"].items():
            for row in block["methods"].values():
                self.assertEqual(len(row["wall_us"]), 11)
                self.assertEqual(row["median"], np.median(row["wall_us"]))
                self.assertLess(row["max_abs"], 1e-5)
                if task != "contrast":
                    self.assertEqual(row["changed"], 0)
        check = json.loads((noise.ROOT/"check.json").read_text())
        ref = json.loads((noise.ROOT/"noise.json").read_text())
        self.assertEqual(check["seeds"], ref["seeds"])
        for actual, expected in zip(check["rows"], ref["rows"], strict=True):
            for m, row in actual.items():
                self.assertEqual(row["changed"], 0)
                self.assertEqual(row["correct"], expected[m]["correct"])
        self.assertEqual((noise.ROOT/"comparison.html").read_text(), render())
