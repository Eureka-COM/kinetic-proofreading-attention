import itertools
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from lab.kpa_controls import flux_terms
from scripts import kpa_binding_probe as binding
from scripts import kpa_evidence_probe as evidence
from scripts import kpa_rank_probe as rank
from scripts import kpa_slot_probe as slots
from scripts import kpa_slot_stress as stress
from scripts import kpa_write_probe as write
from scripts.plot_kpa_directions import render

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_directions"


class DirectionTests(unittest.TestCase):
    def test_original_flux_and_symmetrization(self):
        sim = np.random.default_rng(3).uniform(-1, 1, (31, 4))
        result = write.scores(sim)
        log_flux = []
        for i in range(4):
            x = torch.from_numpy(np.roll(sim, i, axis=-1))
            num, _ = flux_terms(4*x, 2-2*x[:, 1:], rank.G0, rank.G1)
            log_flux.append(num.squeeze(-1).log().numpy())
        np.testing.assert_allclose(result["flux"], log_flux[0], atol=1e-12)
        np.testing.assert_allclose(result["cyclic_flux"], np.mean(log_flux, axis=0), atol=1e-12)

    def test_ranking_bounds(self):
        rng = np.random.default_rng(22)
        q, keys = rng.normal(size=(5, 4, 16)), rng.normal(size=(96, 4, 16))
        cases = rank.bounds(q, keys)
        dots = torch.from_numpy((q[:, None]*keys).sum(-1)/4)
        dist = torch.from_numpy(((q[:, None, 1:]-keys[:, 1:])**2).mean(-1))
        reference, _ = flux_terms(dots, dist, rank.G0, rank.G1)
        for name, (score, stages) in cases.items():
            if name != "dot_norm":
                np.testing.assert_allclose(score, reference.squeeze(-1).numpy())
            metrics = rank.tally(score, stages, 0 if name == "flux" else 3)
            self.assertLessEqual(metrics["pair_fraction"], metrics["tile_fraction"])
            for a, b in zip(stages, stages[1:]):
                self.assertTrue(np.all(b <= a+1e-10))
            for i, row in enumerate(score):
                cols = np.arange(len(keys))
                for stage in stages:
                    cols = cols[stage[i, cols] >= np.sort(row)[-4]]
                refined = cols[np.argsort(row[cols])[-4:]]
                self.assertEqual(set(refined), set(np.argsort(row)[-4:]))

    def test_delta_and_versions(self):
        ids = np.array([1, 2, 0, 2, 1])
        ok = np.array([True, True, True, False, True])
        last = write.latest(4, ids, ok)
        np.testing.assert_array_equal(last, [2, 4, 1, -1])
        keys, v = np.eye(64)[:4], np.eye(64)[10:15]
        state = binding.update(keys[ids[ok]], v[ok])
        np.testing.assert_allclose(keys[:3] @ state, v[last[:3]])
        np.testing.assert_allclose(keys[3] @ state, 0)

    def test_packing(self):
        keys, _ = write.addresses(512, np.random.default_rng(300))
        for bits, size in [(1, 4096), (2, 8192), (32, 131072)]:
            packed = slots.pack(keys, bits)
            self.assertEqual(packed.nbytes, size)
            y = slots.unpack(packed, bits)
            if bits == 32:
                np.testing.assert_allclose(y, keys, atol=1e-6)
            else:
                expected = np.sign(keys)
                if bits == 2:
                    expected *= np.where(np.abs(keys) >= 1., 1.5, .5)
                np.testing.assert_allclose(y, 4*write.unit(expected))

    def test_stress_is_paired(self):
        keys, ids, mask, q, noise = stress.queries(22101, 0.)
        for rho in stress.COSINES:
            k, t, valid, x, err = stress.queries(22101, rho)
            for a, b in zip((keys, ids, mask, q[mask], noise), (k, t, valid, x[valid], err)):
                np.testing.assert_array_equal(a, b)
            cos = (k[t[~valid]]*x[~valid]).sum(-1)/16
            np.testing.assert_allclose(cos.min(1), rho, atol=1e-12)
            np.testing.assert_array_equal((cos < .999).sum(1), 1)

    def test_repeated_evidence(self):
        scores = np.arange(1000) // 3
        threshold = evidence.cutoff([scores])
        self.assertLessEqual(np.count_nonzero(scores >= threshold), 8)
        d = json.loads((ROOT/"evidence.json").read_text())
        self.assertTrue(set(d["test_seeds"]).isdisjoint(d["calibration_seeds"]))
        for b in evidence.BITS:
            for n in evidence.COUNTS:
                self.assertEqual(d["rows"][f"{b}/1.0/{n}"], d["rows"][f"{b}/1.0/1"])
        for label, group in d["rows"].items():
            for rule, rows in group.items():
                for key in ("correct", "spurious"):
                    self.assertEqual(d["summary"][label][rule][key], np.mean([r[key] for r in rows]))

    def test_chart(self):
        self.assertEqual((ROOT/"comparison.html").read_text(), render())

    def test_archive(self):
        def archive(name):
            return json.loads((ROOT/(name+".json")).read_text())
        baseline = archive("write")
        for n, case in itertools.product(write.SIZES, ("clean", "unreliable")):
            data = baseline["sizes"][str(n)]
            rows = data[case]["rows"]
            self.assertEqual(write.summarize(rows), data[case]["summary"])
            self.assertEqual(rows[0], write.trial(n, write.SEEDS[0], data["limits"], case=="unreliable"))
        for n, record in archive("binding")["sizes"].items():
            self.assertEqual(record["rows"][0], binding.trial(binding.SEEDS[0], int(n)))
        for bits, row in archive("slots").items():
            self.assertEqual(row["bytes"], 512*(8*int(bits)+1)+64)
            for name, summary in row["summary"].items():
                for key in ("top1", "correct", "spurious"):
                    self.assertEqual(summary[key], np.mean([v["rules"][name][key] for v in row["rows"]]))
        for name, group in archive("stress").items():
            for rule, values in group["summary"].items():
                for key, v in values.items():
                    self.assertEqual(v, np.mean([r["rules"][rule][key] for r in group["rows"]]))
        self.assertEqual(archive("rank"), rank.run())
