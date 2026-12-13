"""Run with TRITON_INTERPRET=1 on CPU or directly with a CUDA GPU."""
import os
import unittest

import torch

from lab.flash_kpa import HAS_TRITON, DEFAULT_TILES, flash_kpa_triton

from tests.test_flash_variants import parity


def _grads(variant, device, length, tiles):
    torch.manual_seed(97)
    b, h, d = 2, 2, 16
    rand = lambda *s: torch.randn(*s, device=device, requires_grad=True)
    q0, k0, v = rand(b, h, length, d), rand(b, h, length, d), rand(b, h, length, 64)
    qm, km = rand(b, h, 3, length, d), rand(b, h, 3, length, d)
    g0 = (torch.rand(1, h, 3, 1, 1, device=device) + .1).requires_grad_()
    g1 = (torch.rand(1, h, 3, 1, 1, device=device) + .1).requires_grad_()
    inputs = (q0, k0, qm, km, v, g0, g1)
    out = flash_kpa_triton(*inputs, "ieee", variant=variant, tiles=tiles)
    return torch.autograd.grad(out, inputs, torch.randn_like(out))


@unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                     "requires CUDA or the Triton interpreter")
class DkvAltTests(unittest.TestCase):
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"

    def test_parity_against_eager(self):
        for variant in ("reduce", "key_reduce"):
            for length, tiles in ((1, DEFAULT_TILES), (137, (32, 64, 32, 64)),
                                  (71, (32, 32, 64, 16, 16, 32))):
                with self.subTest(variant=variant, length=length):
                    parity(variant, "ieee", self.device, length, tiles, launch=(4, 1, 4, 1, 2, 1))

    def test_matches_original_kernel(self):
        # dK/dV must be bitwise identical; only the dgamma summation order changes.
        for variant, length, tiles in (("reuse", 137, (64, 32, 64, 16, 32, 32)),
                                       ("key_major", 100, (32, 32, 32, 32, 16, 64)),
                                       ("reuse", 50, DEFAULT_TILES)):
            with self.subTest(variant=variant):
                ref = _grads(variant, self.device, length, tiles)
                alt = "key_reduce" if variant == "key_major" else "reduce"
                new = _grads(alt, self.device, length, tiles)
                for name, a, b in zip(("dq0", "dk0", "dqm", "dkm", "dv"), new[:5], ref[:5]):
                    if self.device == "cpu":
                        self.assertTrue(torch.equal(a, b), name)
                    else:  # FMA contraction may differ after the constant fold.
                        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
                for a, b in zip(new[5:], ref[5:]):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
