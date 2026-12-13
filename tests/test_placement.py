import os
import unittest

import torch

from lab.flash_kpa import HAS_TRITON
from lab.kpa_local import TangentAttention
from lab.model import ModelConfig, build_model_and_optimizer
from scripts.kpa_placement import BOTH, FULL, GATE, METHODS, PART, TOP, BoundedRead, read_mask


def small(idea):
    torch.manual_seed(103)
    cfg = ModelConfig(idea_id=idea, n_layers=6, d_model=128, n_heads=2, d_ff=192,
                      max_seq_len=35, vocab_size=64)
    return build_model_and_optimizer(cfg)[0]


class PlacementTests(unittest.TestCase):
    def test_topology(self):
        ref = small(PART)
        x = torch.randint(0, 64, (2, 35))
        for idea in METHODS:
            if idea == GATE:
                continue
            model = small(idea)
            for i, block in enumerate(model.blocks):
                m = block.attn
                self.assertEqual(isinstance(m, TangentAttention), i >= 2 or idea in (PART, FULL))
                self.assertEqual(m.cos.size(-1), 32 if idea in (FULL, BOTH) else 8)
                torch.testing.assert_close(m.qkv.weight, ref.blocks[i].attn.qkv.weight)
            model(x).square().mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    @torch.no_grad()
    def test_reads(self):
        x = torch.randint(0, 64, (2, 35))
        for idea in METHODS:
            model = small(idea)
            ref = model(x)
            for mode in ("window", "first", "second"):
                mask = read_mask(mode, 35, 8, "cpu")
                self.assertFalse(mask.triu(1).any())
                torch.testing.assert_close(mask.sum(1), torch.arange(1, 36).clamp_max(8))
                self.assertEqual(mask[-1].nonzero().flatten().tolist(),
                                 [dict(first=0, second=1, window=27)[mode], *range(28, 35)])
                with BoundedRead(mask) as scope:
                    y = model(x)
                self.assertEqual(scope.calls, 6)
                torch.testing.assert_close(y[:, :8], ref[:, :8])
                torch.testing.assert_close(model(x), ref)

    @torch.no_grad()
    def test_fade(self):
        mask = read_mask("fade", 35, 8, "cpu")
        self.assertTrue(torch.isneginf(mask[0, 1:]).all())
        torch.testing.assert_close(mask[-1, -8:], torch.zeros(8))
        self.assertEqual(mask[-1, -10].item(), -1.)
        x = torch.randint(0, 64, (2, 35))
        model = small(GATE)
        ref = model(x)
        with BoundedRead(mask) as scope:
            actual = model(x)
        self.assertEqual(scope.calls, 6)
        torch.testing.assert_close(actual[:, :8], ref[:, :8])
        self.assertFalse(torch.equal(actual[:, 8:], ref[:, 8:]))

    @unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                         "Triton interpreter or CUDA")
    def test_mixed_fusion(self):
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        x = torch.randint(0, 64, (2, 35), device=device)
        for idea in (TOP, BOTH):
            m = small(idea).to(device)
            y = m(x)
            grad = torch.autograd.grad(y.square().mean(), tuple(m.parameters()))
            for b in m.blocks:
                if isinstance(b.attn, TangentAttention):
                    b.attn.use_fused_gain = True
            z = m(x)
            torch.testing.assert_close(y, z)
            torch.testing.assert_close(grad, torch.autograd.grad(z.square().mean(), tuple(m.parameters())))
