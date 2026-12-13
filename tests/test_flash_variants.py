"""Run with TRITON_INTERPRET=1 on CPU or directly with a CUDA GPU."""
import os
import unittest

import torch
from torch.nn import functional as F

from lab.flash_kpa import HAS_TRITON, flash_kpa_triton, DEFAULT_TILES
from lab.kpa_controls import pair_terms
from lab.plugins.v3_iso_ablations import _proofread_core_eager


def parity(variant, precision, device, length=73, tiles=DEFAULT_TILES, tail=False, launch=(4, 2, 4, 2), near=False):
    torch.manual_seed(4321)
    b, h, t, d = 2, 2, length, 16
    def rand(*shape):
        return torch.randn(*shape, device=device, requires_grad=True)

    q, k = rand(b, t, h, 4, d), rand(b, t, h, 4, d)
    if near:
        with torch.no_grad():
            k.copy_(q + .005 * torch.randn_like(q))
    if tail:
        with torch.no_grad():
            q[..., 0, :] = 1.
            k[..., 0, :] = -5.
    q, k = q.permute(0, 2, 3, 1, 4), k.permute(0, 2, 3, 1, 4)
    q0, k0 = q[:, :, 0], k[:, :, 0]
    qm, km = q[:, :, 1:], k[:, :, 1:]
    v = rand(b, t, h, 64).transpose(1, 2)
    a, c = rand(1, h, 3, 1, 1), rand(1, h, 3, 1, 1)
    inputs = (q0, k0, qm, km, v, a, c)
    g0, g1 = F.softplus(a) + 1e-3, F.softplus(c)
    if variant == "fixed":
        qs = torch.cat([q0.unsqueeze(2), qm], 2).transpose(2, 3)
        ks = torch.cat([k0.unsqueeze(2), km], 2).transpose(2, 3)
        u, _ = pair_terms(qs, ks, g0.view(1, h, 1, 3), g1.view(1, h, 1, 3))
        ref = (u / u.sum(-1, keepdim=True).clamp_min(1e-30)) @ v
    else:
        mask = torch.ones(t, t, device=device).tril()
        ref = _proofread_core_eager(*inputs, mask, 3, d, True, True)
    out = flash_kpa_triton(*inputs[:5], g0, g1, precision, variant=variant, tiles=tiles, launch=launch)
    grad = torch.randn_like(v)
    expected = (ref, *torch.autograd.grad(ref, inputs, grad, retain_graph=True))
    actual = (out, *torch.autograd.grad(out, inputs, grad))
    errors = {}
    for name, x, y in zip(("out", "dq0", "dk0", "dqm", "dkm", "dv", "dg0", "dg1"), actual, expected):
        err = (x-y).abs().max().item()
        scale = y.abs().max().item()
        limit = {"ieee": 2e-5, "tf32": .015, "bf16": .06}[precision]
        if not err <= limit * max(1., scale):
            raise AssertionError((variant, precision, length, name, err, scale))
        errors[name] = err
    return errors


@unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                     "requires CUDA or the Triton interpreter")
class FlashVariantTests(unittest.TestCase):
    def test_variants(self):
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        for variant in ("legacy", "packed", "reuse", "fixed", "key_major"):
            for length, tiles in ((1, DEFAULT_TILES), (73, DEFAULT_TILES), (137, (32, 64, 32, 64))):
                with self.subTest(variant=variant, length=length):
                    parity(variant, "ieee", device, length, tiles)
        for variant in ("reuse", "key_major"):
            parity(variant, "ieee", device, length=71, tiles=(32, 32, 64, 16, 16, 32),
                   launch=(4, 1, 4, 1))
        parity("fixed", "ieee", device, length=7, tail=True)
        parity("reuse", "ieee", device, length=137, tiles=(64, 32, 64, 16),
               launch=(4, 1, 4, 1))

    def test_controlled_layer(self):
        from lab.kpa_controls import ControlledAttention
        from lab.model import ModelConfig
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        torch.manual_seed(171)
        for mode, variant in (("kpa", "reuse"), ("kpa", "key_major"), ("proof_fixed", "fixed"),
                              ("dot_mass", "reuse"), ("proof", "fixed")):
            layer = ControlledAttention(ModelConfig(d_model=128, n_heads=2), mode).to(device)
            x = torch.randn(1, 39, 128, device=device, requires_grad=True)
            dy = torch.randn_like(x)
            inputs = (x, *layer.parameters())
            ref = layer(x)
            expected = torch.autograd.grad(ref, inputs, dy)
            layer.flash_variant = variant
            layer.flash_dot_prec = "ieee"
            actual = layer(x)
            torch.testing.assert_close(actual, ref, rtol=1e-4, atol=3e-6)
            for a, b in zip(torch.autograd.grad(actual, inputs, dy), expected):
                torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)
