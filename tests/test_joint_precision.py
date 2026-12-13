"""Whole-head joint gradients vs the independent two-pass implementation."""
import os
import unittest

import torch

from lab.flash_kpa import HAS_TRITON, flash_kpa_heads


def errors(precision, variant, length, device, near=False, storage=torch.bfloat16):
    torch.manual_seed(139)
    shape = (1, 2, length, 64)
    q, k, v = (torch.randn(*shape, device=device, dtype=storage) for _ in range(3))
    if near:
        k = (q.float() + .005*k.float()).to(storage)
    rates = [torch.rand(1, 2, 3, 1, 1, device=device)+.1 for _ in range(2)]
    xs = [x.requires_grad_() for x in (q, k, v, *rates)]
    dy = torch.randn(*shape, device=device)

    def run(joint):
        y = flash_kpa_heads(*xs, precision, joint=joint, variant=variant if joint else "reuse",
                            tiles=(32, 32, 32, 16), launch=(4, 1, 2, 1))
        return (y, *torch.autograd.grad(y, xs, dy))

    reference, test = run(False), run(True)
    result = {}
    for name, ref, value in zip(("output", "dq", "dk", "dv", "g0", "g1"), reference, test):
        if value.dtype != ref.dtype or value.shape != ref.shape or not value.isfinite().all():
            raise AssertionError(name)
        diff = (ref.float()-value.float()).abs()
        result[name] = dict(max_abs=diff.max().item(),
                            relative_l2=(diff.norm()/ref.float().norm().clamp_min(1e-10)).item())
    return result


@unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                     "requires CUDA or Triton interpreter")
class JointPrecisionTests(unittest.TestCase):
    def test_joint_heads(self):
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        for precision in ("ieee", "bf16"):
            for variant in ("reuse", "reduce"):
                with self.subTest(precision=precision, variant=variant):
                    # Use FP32 storage in the interpreter. Its BF16 conversion
                    # truncates values, whereas torch casts round to nearest.
                    e = errors(precision, variant, 37, device, near=True, storage=torch.float32)
                    self.assertEqual(e["output"]["max_abs"], 0)
                    for name, row in e.items():
                        self.assertLess(row["relative_l2"], .015 if precision == "bf16" else 2e-5, name)
