import hashlib
import json
import tempfile
import unittest

import numpy as np

from scripts import kpa_views as data
from scripts.bench_kpa_views import Inputs, build, SOURCE, VIEWS
from scripts.kpa_contrast import unit
from scripts.kpa_screen_followup import predict


class ViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.kernels = build(cls.tmp.name)
        rng = np.random.default_rng(521)
        cls.q = 4*unit(rng.normal(size=(27, 4, 16)))
        keys = 4*unit(rng.normal(size=(79, 4, 16)))
        keys[:12] = cls.q[:12]
        cls.bank = keys, np.eye(10)[rng.integers(10, size=len(keys))]
        cls.y = rng.integers(10, size=len(cls.q))

    def test_projection_is_key_only(self):
        rng = np.random.default_rng(22)
        x = rng.normal(size=(200, 27))
        x[:, 1] = 1
        a = data.project(x, np.arange(100))
        x[100:] *= 100
        b = data.project(x, np.arange(100))
        np.testing.assert_allclose(a[:100], b[:100], atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), 4.)

    def test_accumulated_calibration(self):
        hits, kept = data.grid_counts(self.bank, self.q, self.y)
        for fam in ("power", "dot", "min"):
            for j, threshold in enumerate([-2., *data.MASKS]):
                settings = {i: ("screen_"+fam, threshold, p) for i, p in enumerate(data.POWERS)}
                out, n = predict(self.q, self.bank, settings)
                for i, x in out.items():
                    self.assertEqual(kept[j], n[i])
                    self.assertEqual(hits[fam][i, j], (data.classify(x) == self.y).sum())

    def test_compiled_modes(self):
        batch = Inputs(self.kernels, self.q, self.bank)
        for p in data.POWERS:
            methods = {name: (name, .35 if name.startswith("screen") else -2.,
                              1. if name == "kpa" else p)
                       for name in ("dot", "power", "kpa", "screen_dot", "screen_power", "screen_min")}
            ref, _ = predict(self.q, self.bank, methods)
            for name, cfg in methods.items():
                for approx in ([False, True] if name.startswith("screen") else [False]):
                    fn, args = batch.call(cfg, approx)
                    fn(*args)
                    np.testing.assert_allclose(batch.y, ref[name], atol=1e-5, rtol=1e-5)

    def test_prefilter_close_to_boundary(self):
        rng = np.random.default_rng(87)
        for threshold in data.MASKS:
            z = rng.normal(size=(257, 4, 16))
            q = self.q[0, 0]/4
            u = unit(z[:, 0]-(z[:, 0] @ q)[:, None]*q)
            x = threshold + rng.uniform(-.0005, .0005, (len(u), 1))
            z[:, 0] = q*x + u*np.sqrt(1-x*x)
            bank = 4*unit(z), rng.normal(size=(len(u), 10))
            batch = Inputs(self.kernels, self.q[:1], bank)
            rows = []
            for fast in (False, True):
                trace = np.zeros((1, len(u)+1), dtype="i")
                fn, args = batch.call(("screen_power", threshold, 8.), fast, trace)
                fn(*args)
                rows.append(trace[0, 1:trace[0, 0]+1])
            np.testing.assert_array_equal(*rows)
            self.assertGreater(len(rows[0]), 0)
            self.assertLess(len(rows[0]), len(u))

    def test_archive(self):
        results = json.loads((data.ROOT/"results.json").read_text())
        bench = json.loads((data.ROOT/"bench.json").read_text())
        for f in (SOURCE, VIEWS):
            self.assertEqual(bench["sources"][f.name], hashlib.sha256(f.read_bytes()).hexdigest())
        for group, block in results.items():
            chosen = data.choose({m: np.array(x) for m, x in block["calibration_hits"].items()},
                                 block["calibration_kept"])
            self.assertEqual(json.loads(json.dumps(chosen)), block["selected"])
            for name, row in bench["results"][group]["stats"].items():
                raw = block["results"][name.removesuffix("_int8")]
                self.assertEqual(row["kept"], raw["kept"])
                self.assertEqual(row["correct"], raw["correct"])
                self.assertEqual(row["changed"], 0)
                self.assertEqual(row["unequal_ids"], 0)
                self.assertLess(row["max_abs"], 1.e-5)

    def test_followup(self):
        d = json.loads((data.ROOT/"repeat.json").read_text())
        self.assertEqual(len(d["digits"]), 20)
        self.assertEqual(sum(row["count"] for row in d["har"]), 2947)
        main = json.loads((data.ROOT/"results.json").read_text())["har"]["results"]
        for method in d["har"][0]["correct"]:
            self.assertEqual(sum(row["correct"][method] for row in d["har"]), main[method]["correct"])
        for row in d["digits"]:
            for m, ts in row["wall_us"].items():
                self.assertEqual(len(ts), 13)
                self.assertGreater(min(ts), 0)
                self.assertLessEqual(row["correct"][m], 600)
