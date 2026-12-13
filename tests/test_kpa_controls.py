import unittest

import torch

from lab.kpa_controls import MODES, ControlledAttention, mean_gain, pair_terms, recent_gain
from lab.model import ModelConfig, StandardCausalAttention
from lab.plugins.v3_iso_ablations import IsoKineticProofreadingAttention
from scripts.kpa_factorial import build


class ControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=32)
        self.x = torch.randn(3, 13, 128)

    def test_kpa_forward_and_gradients(self):
        ref = IsoKineticProofreadingAttention(self.cfg)
        model = ControlledAttention(self.cfg, "kpa")
        projections = [ref.q_proj.weight, ref.k_proj.weight, ref.v_proj.weight]
        with torch.no_grad():
            model.qkv.weight.copy_(torch.cat(projections))
            model.proj.weight.copy_(ref.out_proj.weight)
            for raw, g in ((ref.gamma0_raw, model.g0), (ref.gamma1_raw, model.g1)):
                raw.normal_()
                g.copy_(raw.reshape_as(g))
        x = self.x.requires_grad_()
        y = x.detach().clone().requires_grad_()
        a, b = ref(x), model(y)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        z = torch.randn_like(a)
        a.backward(z)
        b.backward(z)
        for original, control in (
            (x.grad, y.grad),
            (torch.cat([w.grad for w in projections]), model.qkv.weight.grad),
            (ref.out_proj.weight.grad, model.proj.weight.grad),
            (ref.gamma0_raw.grad, model.g0.grad),
            (ref.gamma1_raw.grad, model.g1.grad),
        ):
            torch.testing.assert_close(original.reshape_as(control), control, atol=2e-6, rtol=2e-5)

    def test_softmax_reference(self):
        model = ControlledAttention(self.cfg, "full")
        ref = StandardCausalAttention(self.cfg)
        ref.load_state_dict(model.state_dict())
        torch.testing.assert_close(ref(self.x), model(self.x))

    def test_shared_initialization(self):
        ref = build("full", 42).state_dict()
        for mode in MODES:
            current = build(mode, 42).state_dict()
            for key, value in ref.items():
                self.assertTrue(torch.equal(value, current[key]), (key, mode))

    def test_causality_and_gradients(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                model = ControlledAttention(self.cfg, mode)
                y = model(self.x)
                torch.testing.assert_close(model(self.x[:, :6]), y[:, :6])
                y.square().mean().backward()
                for p in model.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)

    def test_mass_at_identical_keys(self):
        q = torch.randn(3, 2, 13, 4, 16)
        k = torch.randn_like(q[:, :, :1]).expand_as(q)
        g0, g1 = torch.rand(2, 1, 2, 1, 3)
        count = torch.arange(1, 14)[None, None, :, None]
        u, load = pair_terms(q, k, g0, g1)
        gain = u.sum(-1, keepdim=True) / (1 + load.sum(-1, keepdim=True))
        torch.testing.assert_close(mean_gain(q, k, count, g0, g1), gain)

    def test_recent_matches_dense_window(self):
        q = torch.randn(2, 3, 29, 4, 16)
        k = torch.randn_like(q)
        g0, g1 = torch.rand(2, 1, 3, 1, 3)
        count = torch.arange(1, 30)[None, None, :, None]
        u, load = pair_terms(q, k, g0, g1)
        for w in (1, 4, 16, 32):
            def estimate(z):
                return (z - z.tril(-w)).sum(-1, keepdim=True) * count / count.clamp_max(w)
            gain = estimate(u) / (1 + estimate(load))
            torch.testing.assert_close(recent_gain(q, k, count, g0, g1, w), gain)

    def test_v3_checkpointed_controls(self):
        from lab.registry import load_all_plugins
        registry = load_all_plugins()
        for name, mode in (("KPA-RECENT16", "dot_recent16"), ("KPA-PROOF-FIXED", "proof_fixed")):
            cfg = ModelConfig(d_model=32, n_heads=2, max_seq_len=256)
            layer = registry[name].builder(cfg)
            ref = ControlledAttention(cfg, mode)
            ref.load_state_dict(layer.state_dict())
            x = torch.randn(1, 256, 32)
            actual, expected = layer(x), ref(x)
            torch.testing.assert_close(actual, expected)
            actual.square().mean().backward()
            expected.square().mean().backward()
            for a, b in zip(layer.parameters(), ref.parameters()):
                torch.testing.assert_close(a.grad, b.grad)

    def test_sliding_window_matches_individual_rows(self):
        for mode in ("full", "kpa", "proof_fixed"):
            layer = ControlledAttention(self.cfg, mode)
            expected = torch.cat([layer(self.x[:, max(i-4, 0):i+1])[:, -1:]
                                  for i in range(self.x.size(1))], dim=1)
            layer.window = 5
            torch.testing.assert_close(layer(self.x), expected, atol=2e-6, rtol=1e-5)

    def test_gain_can_amplify(self):
        q = torch.ones(1, 1, 1, 4, 16) * 3
        u, load = pair_terms(q, q, torch.ones(1, 1, 1, 3), torch.ones(1, 1, 1, 3))
        self.assertGreater((u / (1 + load)).item(), 1.)


if __name__ == "__main__":
    unittest.main()
