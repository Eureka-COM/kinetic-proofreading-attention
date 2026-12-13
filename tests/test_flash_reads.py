"""Fixed-weight read interventions with an independently masked dense reference."""
import os
import unittest

import torch

from lab.flash_kpa import HAS_TRITON, flash_kpa_triton
from lab.kpa_controls import pair_terms
from scripts.kpa_placement import read_mask


@unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                     "requires CUDA or Triton interpreter")
class ReadTests(unittest.TestCase):
    def test_all_reads(self):
        device = torch.device("cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda")
        torch.manual_seed(224)
        t, span = 73, 17
        q, k = (torch.randn(1, 2, t, 4, 16, device=device) for _ in range(2))
        v = torch.randn(1, 2, t, 64, device=device)
        g, h = (torch.rand(1, 2, 1, 3, device=device)+.01 for _ in range(2))
        flux, load = pair_terms(q, k, g, h)
        inputs = (q[..., 0, :], k[..., 0, :], q[..., 1:, :].transpose(2, 3),
                  k[..., 1:, :].transpose(2, 3), v, g.reshape(1, 2, 3, 1, 1), h.reshape(1, 2, 3, 1, 1))
        options = dict(dot_prec="ieee", variant="reuse", tiles=(32, 32, 64, 16), span=span)
        with self.assertRaises(ValueError):
            flash_kpa_triton(*inputs, **options, read="window")
        pos = torch.arange(t, device=device)
        scale = (span/(1.+pos[:, None])).clamp_max(1.)
        with torch.no_grad():
            for name in ("plain", "window", "first", "fade", "den", "both"):
                with self.subTest(mode=name):
                    if name in ("window", "first"):
                        weight = read_mask(name, t, span, device)
                    elif name == "fade":
                        excess = (pos[:, None]-pos[None, :]-(span-1)).clamp_min(0)
                        weight = torch.exp(-excess/(span/4))
                    else:
                        weight = 1.
                    num = (flux*weight) @ v
                    den = (load*weight).sum(-1, keepdim=True)
                    if name in ("den", "both"):
                        den = den*scale
                    if name == "both":
                        num = num*scale
                    out = flash_kpa_triton(*inputs, **options, read=name)
                    torch.testing.assert_close(out, num/(1.+den), rtol=1e-4, atol=5e-6)
                    if name == "window":
                        fast = flash_kpa_triton(*inputs, **options, read="local")
                        torch.testing.assert_close(out, fast, rtol=0, atol=0)
                    if name == "plain":
                        prefix = out[:, :, :span]
                    torch.testing.assert_close(out[:, :, :span], prefix, rtol=1e-4, atol=5e-6)
