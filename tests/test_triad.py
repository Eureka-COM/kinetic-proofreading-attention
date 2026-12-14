import copy
import os
import unittest

from lab.flash_kpa import HAS_TRITON
import torch
from torch.nn import functional as F

from lab.kpa_triad import local_sdpa, Adjacent, LAYERS
from lab.model import ModelConfig, apply_rope
from lab.plugins.v3_iso_ablations import QueryGatedAbstentionAttention
from scripts.kpa_triad import swap_history, decay
from scripts.summarize_kpa_triad import SEEDS, order


def mask(t):
    p = torch.arange(t)
    return (p[:, None] >= p) & (p[:, None]//64-p//64 <= 1)


class TriadTests(unittest.TestCase):
    def test_sdpa(self):
        torch.manual_seed(6)
        for t in (128, 256, 384):
            args = [torch.randn(2, 3, t, 8, dtype=torch.double, requires_grad=True) for _ in range(3)]
            a = local_sdpa(*args)
            b = F.scaled_dot_product_attention(*args, attn_mask=mask(t))
            dy = torch.randn_like(a)
            torch.testing.assert_close(a, b)
            for x, y in zip(torch.autograd.grad(a, args, dy), torch.autograd.grad(b, args, dy)):
                torch.testing.assert_close(x, y)
        with self.assertRaises(ValueError):
            local_sdpa(*(x[:, :, :220] for x in args))

    def test_mass(self):
        from lab.kpa_controls import pair_terms
        cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=256)
        a = Adjacent(QueryGatedAbstentionAttention(cfg), "kinetic", fused=False)
        x = torch.randn(1, 256, 128)
        q, k, v = a.qkv(x).view(1, 256, 3, 2, 64).transpose(1, 3).unbind(2)
        q, k = [apply_rope(z, a.cos, a.sin) for z in (q, k)]
        u, l = pair_terms(q.unflatten(-1, (4, 16)), k.unflatten(-1, (4, 16)),
                          (F.softplus(a.g0)+.001).reshape(1, 2, 1, 3),
                          F.softplus(a.g1).reshape(1, 2, 1, 3))
        m = mask(256)
        weights = u*m/(1+(l*m).sum(-1, keepdim=True))
        def project(z):
            return a.proj(z.transpose(1, 2).reshape_as(x))
        torch.testing.assert_close(a(x), project(weights @ v))
        a.intervention = "mass"
        with self.assertRaises(ValueError):
            a(x)
        a.eval()
        z = weights.sum(-1, keepdim=True)*F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        torch.testing.assert_close(a(x), project(z))

    @unittest.skipUnless(HAS_TRITON and os.getenv("TRITON_INTERPRET") == "1",
                         "needs Triton CPU interpreter")
    def test_train_mass(self):
        torch.manual_seed(140)
        cfg = ModelConfig(d_model=64, n_heads=1, max_seq_len=128)
        eager = Adjacent(QueryGatedAbstentionAttention(cfg), "kinetic", fused=False)
        eager.train_mass = True
        fused = copy.deepcopy(eager)
        fused.fused = fused.direct_softmax = True
        x = torch.randn(1, 128, 64, requires_grad=True)
        dy = torch.randn_like(x)
        y, z = fused(x), eager(x)
        torch.testing.assert_close(y, z, atol=1e-6, rtol=1e-4)
        grads = [torch.autograd.grad(out, [x, *model.parameters()], dy)
                 for model, out in ((fused, y), (eager, z))]
        for a, b in zip(*grads):
            self.assertGreater(a.norm().item(), 0)
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)
        fused.train_mass = False
        fused.eval()
        fused.intervention = "mass"
        with torch.no_grad():
            for direct in (True, False):
                fused.direct_softmax = direct
                torch.testing.assert_close(fused(x), z, atol=1e-6, rtol=1e-4)

    def test_swap(self):
        x = torch.arange(20).view(2, 10)
        donor = x+100
        y = swap_history(x, donor, 4)
        torch.testing.assert_close(y[:, -4:], x[:, -4:])
        torch.testing.assert_close(y[:, :-4], donor[:, :-4])
        torch.testing.assert_close(swap_history(y, x, 4), x)
        self.assertEqual(decay(-.1), 1.)
        self.assertAlmostEqual(decay(1.1), .1)

    def test_fit_bias(self):
        from scripts.kpa_triad_long import fit_bias
        torch.manual_seed(1987)
        x = torch.randn(2, 64, 12)
        target = torch.linspace(.01, .99, 12)
        bias = fit_bias(x, target)
        torch.testing.assert_close((x+bias).sigmoid().mean((0, 1)), target, atol=2e-6, rtol=0.)

    def test_order(self):
        rows = [order(s) for s in SEEDS]
        for seq in [*rows, *zip(*rows)]:
            self.assertEqual(set(seq), set(LAYERS))
        self.assertEqual(len({p for r in rows for p in zip(r, r[1:])}), 30)
