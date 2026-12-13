import os
import unittest

import torch
from torch.nn import functional as F

from lab.flash_kpa import HAS_TRITON
from lab.kpa_controls import pair_terms
from lab.kpa_far import FarAttention
from lab.model import ModelConfig, build_model_and_optimizer


def parity(mode, device, prec="ieee"):
    torch.manual_seed(69)
    cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=83)
    m = FarAttention(cfg, mode, span=17).to(device)
    x = torch.randn(2, 83, 128, device=device, requires_grad=True)
    args = (x, *m.parameters())
    grad = torch.randn_like(x)

    def run(variant):
        m.flash_variant = variant
        m.flash_dot_prec = prec
        m.flash_tiles = (32, 32, 64, 16)
        m.flash_launch = (4, 1, 4, 1)
        y = m(x)
        return (y, *torch.autograd.grad(y, args, grad))

    ref, actual = run(None), run("reuse")
    err = {}
    for name, r, z in zip(("out", "dx", *dict(m.named_parameters())), ref, actual):
        e = (z-r).abs().max().item()
        if not e <= (3e-5 if prec == "ieee" else .015)*max(1., r.abs().max().item()):
            raise AssertionError((name, e))
        err[name] = e
    return err


class FarTests(unittest.TestCase):
    def test_exact_mask(self):
        torch.manual_seed(23)
        cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=37)
        q, k, v = torch.randn(3, 2, 2, 37, 64)
        for w in (1, 9, 36):
            m = FarAttention(cfg, "proof", w).eval()
            u, load = pair_terms(q.unflatten(-1, (4, 16)), k.unflatten(-1, (4, 16)),
                                 F.softplus(m.g0)+.001, F.softplus(m.g1))
            weights = u.tril(-w) / (1+load.tril(-w).sum(-1, keepdim=True))
            torch.testing.assert_close(m.distant(q, k, v), (weights @ v)[:, :, w:])
            mass = m.distant(q, k, torch.ones_like(v))
            m.intervention = "uniform"
            torch.testing.assert_close(mass, m.distant(q, k, torch.ones_like(v)))

    def test_prefix_and_disable(self):
        cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=35)
        x = torch.randn(2, 35, 128)
        for mode in ("proof", "mass", "dot"):
            m = FarAttention(cfg, mode, 9)
            y = m(x)
            for t in (8, 9, 10, 19):
                torch.testing.assert_close(m(x[:, :t]), y[:, :t])
            m.intervention = "off"
            with self.assertRaises(ValueError):
                m(x)
            m.eval()
            ref = FarAttention(cfg, "near", 9)
            ref.load_state_dict(m.state_dict(), strict=False)
            torch.testing.assert_close(m(x), ref(x))
            m.intervention = "uniform"
            torch.testing.assert_close(m(x[:, :14]), m(x)[:, :14])

    def test_shared_parameters(self):
        ref = None
        for idea in ("KPA-NEAR", "KPA-GLOBAL", "KPA-FAR", "KPA-FAR-DOT", "KPA-FAR-MASS"):
            torch.manual_seed(12)
            model, _ = build_model_and_optimizer(ModelConfig(idea_id=idea, d_model=128, n_heads=2,
                                                              n_layers=3, d_ff=192, vocab_size=64))
            state = {k: v for k, v in model.named_parameters() if not k.endswith((".g0", ".g1"))}
            if ref is None:
                ref = state
            torch.testing.assert_close(state, ref)
            model(torch.randint(0, 64, (1, 81))).square().mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    @unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1"
                         or torch.cuda.is_available()), "Triton interpreter or CUDA")
    def test_fusion(self):
        for mode in ("mass", "proof"):
            parity(mode, torch.device("cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"))

    def test_counterfactual(self):
        from scripts.kpa_far import recall_batch, recall_logits
        x, y, swap, alt = recall_batch(64, 128, torch.Generator().manual_seed(1), "cpu")
        torch.testing.assert_close(x[:, 16:], swap[:, 16:])
        torch.testing.assert_close(x[:, :16].sort(1).values, swap[:, :16].sort(1).values)
        for inputs, labels in ((x, y), (swap, alt)):
            for seq, label in zip(inputs, labels):
                mapping = dict(zip(seq[:16:2].tolist(), seq[1:16:2].tolist()))
                self.assertEqual(mapping.get(seq[-1].item(), 48)-32, label.item())
        self.assertEqual((y != alt).sum().item(), 48)
        cfg = ModelConfig(vocab_size=64, d_model=128, n_layers=3, n_heads=2,
                          d_ff=256, max_seq_len=256, idea_id="KPA-NEAR")
        model, _ = build_model_and_optimizer(cfg)
        for block in model.blocks:
            block.attn.span = 16
        with torch.no_grad():
            a, b = recall_logits(model, x[:4]), recall_logits(model, swap[:4])
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, model(x[:4])[:, -1, 32:49])

    def test_same_row_mass_and_disjoint_values(self):
        cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=25)
        torch.manual_seed(714)
        q, k = torch.randn(2, 2, 2, 25, 64)
        proof = FarAttention(cfg, "proof", 8).eval()
        mass = FarAttention(cfg, "mass", 8).eval()
        mass.load_state_dict(proof.state_dict())
        const = torch.ones_like(q)
        torch.testing.assert_close(proof.distant(q, k, const), mass.distant(q, k, const))
        v = torch.randn_like(q, requires_grad=True)
        for layer in (proof, mass):
            # Original query at 13 can see only 0..5 through the far branch.
            grad, = torch.autograd.grad(layer.distant(q, k, v)[:, :, 5].sum(), v)
            self.assertTrue((grad[:, :, :6] > 0).all())
            self.assertEqual(torch.count_nonzero(grad[:, :, 6:]).item(), 0)

    def test_explicit_pair_task(self):
        from scripts.kpa_far_pairs import sample
        x, values, swapped, y, alt = sample(128, 24, torch.Generator().manual_seed(79))
        slot = (x[:, :8] == x[:, -1:]).long()
        self.assertTrue((slot.sum(1) == 1).all())
        self.assertTrue((y != alt).all())
        torch.testing.assert_close((slot*values).sum(1)-32, y)
        torch.testing.assert_close((slot*swapped).sum(1)-32, alt)
        torch.testing.assert_close(values.sort(1).values, swapped.sort(1).values)
