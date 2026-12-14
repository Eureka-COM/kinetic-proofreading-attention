import itertools
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from lab.kpa_controls import flux_terms
from scripts import kpa_contrast as probe

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_contrast"


class ContrastTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(704)
        self.signs = np.array(list(itertools.product((-1, 1), repeat=2)))
        self.q, self.k = probe.pairs(self.signs, .65)

    def test_norms_and_shared_center(self):
        for contrast, shift, _ in probe.GRID:
            q, k = probe.pairs(self.signs, contrast, shift)
            np.testing.assert_allclose(np.linalg.norm(k, axis=-1), 4.)
            sim = (q[:, None]*k).sum(-1)/16
            np.testing.assert_allclose(sim[:, 0], .25)
            np.testing.assert_allclose(sim[:, 1, 1:3].mean(1), .25+shift)
            if not shift:
                np.testing.assert_allclose(k[:, 0].mean(0), k[:, 1].mean(0), atol=1e-14)
                np.testing.assert_allclose(sim.sum(-1), 1.)

    def test_arbitrary_affine(self):
        for _ in range(25):
            a = self.rng.normal(size=64)
            weights = probe.weights(self.q, self.k, a)
            stats = probe.metrics(weights["affine"])
            self.assertAlmostEqual(stats["preference"], .5)
            self.assertAlmostEqual(stats["share"], .5)
        self.assertEqual(probe.metrics(weights["kpa"])["preference"], 1.)
        self.assertEqual(probe.metrics(weights["kpa"][:, ::-1])["preference"], 0.)

    def test_true_operator(self):
        r = np.linalg.qr(self.rng.normal(size=(64, 64)))[0]
        for q, k in [(self.q, self.k), probe.rotate(self.q, self.k, r)]:
            q_t, k_t = torch.from_numpy(q[:, None]), torch.from_numpy(k)
            dot = (q_t*k_t).sum(-1)
            dist = ((q_t-k_t)**2).mean(-1)[..., 1:]
            w = probe.weights(q, k, self.rng.normal(size=64))
            np.testing.assert_allclose(w["dot"], (dot.sum(-1)/8).softmax(-1).numpy())
            for name, g1 in (("no_distance", 0.), ("kpa", probe.G1)):
                u, load = flux_terms(dot/4, dist, probe.G0, g1)
                expected = u/(1+load.sum(1, keepdim=True))
                np.testing.assert_allclose(w[name], expected.squeeze(-1).numpy(), rtol=1e-12)

    def test_saved_results(self):
        data = json.loads((ROOT/"results.json").read_text())
        self.assertEqual(len(data["rows"]), 54)
        primary = data["primary"]
        self.assertEqual(primary, data["rows"][2*probe.GRID.index(probe.PRIMARY)])
        for name, threshold in (("dot", .2), ("minimum", .05)):
            diffs = primary["differences"][name]
            self.assertEqual(data["passes"][name], min(diffs) >= threshold)
            self.assertAlmostEqual(np.mean(diffs), primary["summary"]["kpa"]["preference"]
                                   - primary["summary"][name]["preference"])
        for row in data["rows"]:
            self.assertEqual(row["summary"]["rbf"]["preference"],
                             row["summary"]["dot"]["preference"])

    def test_digits(self):
        try:
            from scripts import kpa_contrast_digits as digits
        except ModuleNotFoundError as exc:
            if exc.name == "sklearn":
                self.skipTest("scikit-learn is needed for the digits check")
            raise
        data = json.loads((ROOT/"digits.json").read_text())
        self.assertEqual(data, json.loads(json.dumps(digits.run())))
        q, k = self.q[:1], self.k[0]
        out = probe.weights(q, k[None], np.zeros(64))
        for name, score in digits.scores(q, k):
            if name in out:
                w = np.exp(score)
                np.testing.assert_allclose(w/w.sum(), out[name]/out[name].sum(), rtol=1e-12)
