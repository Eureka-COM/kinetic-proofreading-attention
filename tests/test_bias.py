import copy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lab.kpa_triad import Adjacent
from lab.model import ModelConfig
from lab.plugins.v3_iso_ablations import QueryGatedAbstentionAttention
from scripts import kpa_bias as study


class BiasTests(unittest.TestCase):
    def test_order(self):
        rows = [study.order(s) for s in study.SEEDS]
        for row in [*rows, *zip(*rows)]:
            self.assertEqual(set(row), set(study.MODES))
        self.assertEqual(len({p for r in rows for p in zip(r, r[1:])}), 30)
        self.assertNotEqual(study.order(8179)[0], "calibrated")

    def test_low_order(self):
        rows = [study.lower_order(s) for s in study.SEEDS]
        self.assertEqual(len(set(rows)), 6)
        for row in rows:
            self.assertEqual(set(row), {"zero_low", "calibrated", "kinetic"})

    def test_new_hold(self):
        size = 4_000_000
        source = SimpleNamespace(tokens=np.arange(size, dtype=np.int32),
                                 n_tokens=size, seq_len=study.LENGTH)
        _, _, meta = study.split(source)
        train, extra, info = study.additional_split(source, meta["spans"])
        self.assertEqual(len(extra), 16)
        self.assertEqual(train.n_tokens, size-32*(study.N+1+2*study.BUFFER))
        starts = train.locate(np.arange(train.ends[-1]))
        self.assertTrue(np.all(np.diff(starts) > 0))
        for a, b in meta["spans"]+info["extra_spans"]:
            i = np.searchsorted(starts, a)
            self.assertEqual(starts[i-1]+study.LENGTH, a-study.BUFFER-1)
            self.assertEqual(starts[i], b+study.BUFFER)
        for ds, (a, b) in zip(extra, info["extra_spans"]):
            np.testing.assert_array_equal(ds.tokens, source.tokens[a:b])

    def test_no_calibration_and_trainable(self):
        cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=128)
        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)])
        for i, block in enumerate(model.blocks):
            attn = QueryGatedAbstentionAttention(cfg)
            block.attn = Adjacent(attn, "gated", fused=False) if i < 2 else attn
        before = model.blocks[-1].attn.gate_proj.bias.clone()

        def factory(seed, mode, lr):
            net = copy.deepcopy(model)
            return net, study.initialize(net, mode), {}

        hashes = {}
        with patch.object(study, "make", side_effect=factory), patch.object(
                study, "calibrate", side_effect=AssertionError("unexpected calibration")):
            for m in ("shared", "shared_low", "zero", "zero_low"):
                net, opt, row = study.setup(SimpleNamespace(), 1, m, .001, True)
                hashes[m] = row
                torch.testing.assert_close(net.blocks[-1].attn.gate_proj.bias, before)
                params = [b.attn.gate_proj.bias for b in net.blocks[:2]]
                for p in params:
                    self.assertTrue(p.requires_grad)
                    self.assertTrue(any(p is q for g in opt.param_groups for q in g["params"]))
                    torch.testing.assert_close(p, torch.full_like(p, -1.52 if m.startswith("shared") else 0.))
                (params[0][0]-params[0][1]).backward()
                opt.step()
                self.assertNotEqual(*params[0].tolist())
                self.assertEqual(*params[1].tolist())
        self.assertEqual(hashes["shared"], hashes["shared_low"])
        self.assertEqual(hashes["zero"], hashes["zero_low"])
        self.assertNotEqual(hashes["zero"]["model_sha256"], hashes["shared"]["model_sha256"])
        self.assertEqual(len({r["common_sha256"] for r in hashes.values()}), 1)

    def test_branch_preserves_peak(self):
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=.0006)
        ds = SimpleNamespace(rng=np.random.default_rng(17))
        rates = []

        def update(net, optimizer, sample, accum):
            self.assertIsNot(net, model)
            rates.append(optimizer.param_groups[0]["lr"])

        with patch.dict("sys.modules", {"scripts.kpa_context": SimpleNamespace(long_eval=None),
                                        "scripts.kpa_budget": SimpleNamespace(DEVICE="cpu", update=update)}):
            study.cooled(model, opt, ds, [], peak_lr=.0006)
        self.assertEqual(len(rates), 80)
        for i, rate in enumerate(rates, 1):
            self.assertAlmostEqual(rate, .0006*(.55+.45*math.cos(i*math.pi/80)))
        self.assertEqual(opt.param_groups[0]["lr"], .0006)
