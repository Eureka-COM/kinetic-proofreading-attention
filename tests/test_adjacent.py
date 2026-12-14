import os
import unittest

import torch
from lab.flash_kpa import HAS_TRITON, flash_kpa_heads
from lab.kpa_controls import pair_terms


def errors(device, t, width, dtype, tiles=(32, 32, 32, 16)):
    torch.manual_seed(199)
    xs = [torch.randn(1, 2, t, 64, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
    xs += [(torch.rand(1, 2, 3, 1, 1, device=device)+.1).requires_grad_() for _ in range(2)]
    y = flash_kpa_heads(*xs, "ieee" if dtype == torch.float32 else "tf32", read="adjacent",
                        span=width, joint=True, tiles=tiles, launch=(4, 1, 2, 1))
    q, k, v, a, b = [x.detach().float().requires_grad_() for x in xs]
    u, load = pair_terms(q.unflatten(-1, (4, 16)), k.unflatten(-1, (4, 16)),
                         a.flatten(2).unsqueeze(2), b.flatten(2).unsqueeze(2))
    blocks = torch.arange(t, device=device)//width
    ok = blocks[:, None]-blocks[None, :] <= 1
    target = ((u*ok) @ v)/(1+(load*ok).sum(-1, keepdim=True))
    grad = torch.randn_like(y)
    ref = torch.autograd.grad(target, (q, k, v, a, b), grad)
    actual = torch.autograd.grad(y, xs, grad)
    return [((x.float()-r).norm()/r.norm().clamp_min(1e-9)).item()
            for x, r in zip((y, *actual), (target, *ref))]


class AdjacentTests(unittest.TestCase):
    def test_alignment(self):
        for joint, span in ((False, 64), (True, 80)):
            with self.assertRaisesRegex(ValueError, "tile-aligned"):
                flash_kpa_heads(*([None]*5), read="adjacent", span=span, joint=joint)

    @unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                         "requires Triton")
    def test_boundaries(self):
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        for t, span, tiles in [(1, 32, (32, 32, 32, 16)), (67, 32, (32, 16, 16, 32)),
                               (139, 64, (32, 32, 64, 16, 32, 16))]:
            self.assertLess(max(errors(device, t, span, torch.float32, tiles)), 1.e-5)
