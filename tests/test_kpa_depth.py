import math
import unittest

import torch
import torch.nn.functional as F

from lab.kpa_controls import flux_terms
from lab.kpa_local import TangentAttention, norm_response
from lab.model import ModelConfig, apply_rope
from lab.registry import load_all_plugins
from scripts.summarize_kpa_depth import norm_bound


class NormTests(unittest.TestCase):
    def test_response(self):
        x = torch.rand(3, 2, 57, 3, dtype=torch.float64, requires_grad=True)
        n = torch.arange(1, 58, dtype=x.dtype)[None, None, :, None]
        g0, g1 = torch.rand(2, 1, 2, 1, 3, dtype=x.dtype)
        u, load = flux_terms(x.new_zeros(4), x, g0, g1)
        ref = u / (1/n + load)
        value, grad = norm_response(x, n, g0, g1)
        torch.testing.assert_close(value, ref)
        torch.testing.assert_close(grad, torch.autograd.grad(ref.log().sum(), x)[0])

    def test_bound_and_sensitivity(self):
        # Cover inputs well beyond typical initialization, including sign reversals.
        rng = torch.Generator().manual_seed(47)
        r = (torch.randn(8, 2, 2048, 3, generator=rng, dtype=torch.float64)*3).exp()
        n = torch.arange(1, 2049, dtype=r.dtype)[None, None, :, None]
        a, c = torch.rand(2, 1, 2, 1, 3, generator=rng, dtype=r.dtype)
        g, grad = norm_response(r, n, a, c)
        self.assertTrue((g <= norm_bound(n)).all())
        self.assertTrue(((r*grad).abs() < 1.).all())
        b = math.log(2)
        d = b + 1e-4 + a + c*r
        self.assertTrue(torch.equal(grad[..., :1] > 0, d[..., :1]**2 < n*b*(b+1e-4)))
        # At position 512 the unconstrained maximum is attainable with small offsets.
        d1 = math.sqrt(512*b*(b+1e-4))
        d2 = math.sqrt(d1*(b+1e-4)/2)
        d3 = math.sqrt(d2*(b+1e-4)/2)
        energy = torch.tensor([d1, d2, d3], dtype=r.dtype) - (b+1e-4+.001)
        self.assertTrue((energy > 0).all())
        g, grad = norm_response(energy, n[:, :, 511:512], .001, 1.)
        self.assertAlmostEqual(g.item(), norm_bound(512))
        self.assertLess(grad.abs().max().item(), 1e-12)

    def test_tangent(self):
        cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=35)
        layer = TangentAttention(cfg)
        q = torch.full((2, 2, 35, 4, 16), layer.center**.5, requires_grad=True)
        a, c = F.softplus(torch.tensor(-1.))+.001, F.softplus(torch.tensor(0.))
        energy = q[..., 1:, :].square().mean(-1)
        expected, _ = norm_response(energy, layer.count, a, c)
        actual = layer.gain(q)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), q)[0],
                                   torch.autograd.grad(expected.sum(), q)[0], rtol=1e-5, atol=1e-7)

    def test_full_rotation_and_causality(self):
        cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=35)
        x = torch.randn(2, 35, 128)
        for name in ("KPA-NORM", "KPA-NORM-FULL", "KPA-TANGENT"):
            layer = load_all_plugins()[name].builder(cfg)
            torch.testing.assert_close(layer(x)[:, :9], layer(x[:, :9]))
            if name == "KPA-NORM-FULL":
                q = x.view(2, 35, 2, 64).transpose(1, 2)
                rot = apply_rope(q, layer.cos, layer.sin)
                def energy(z):
                    return z.unflatten(-1, (4, 16)).square().mean(-1)
                torch.testing.assert_close(energy(q), energy(rot))
