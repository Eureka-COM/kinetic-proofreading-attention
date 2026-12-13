"""Joint dQ+dKV backward vs flash_kpa_triton(variant='reuse').

Run with TRITON_INTERPRET=1 on CPU or directly with a CUDA GPU.
"""
import os
import unittest

import torch
from torch.nn import functional as F

from lab.flash_kpa import HAS_TRITON, flash_kpa_triton
from lab.flash_kpa_joint import flash_kpa_joint

NAMES = ("out", "dq0", "dk0", "dqm", "dkm", "dv", "dg0", "dg1")


def compare(device, length, tiles, launch, precision="ieee", near=False, seed=4321):
    torch.manual_seed(seed)
    b, h, t, d = 2, 2, length, 16

    def rand(*shape):
        return torch.randn(*shape, device=device, requires_grad=True)

    q, k = rand(b, t, h, 4, d), rand(b, t, h, 4, d)
    if near:  # exercise the clamp/act boundary of the squared distance
        with torch.no_grad():
            k.copy_(q + .005 * torch.randn_like(q))
    q, k = q.permute(0, 2, 3, 1, 4), k.permute(0, 2, 3, 1, 4)
    q0, k0, qm, km = q[:, :, 0], k[:, :, 0], q[:, :, 1:], k[:, :, 1:]
    v = rand(b, t, h, 64).transpose(1, 2)
    a, c = rand(1, h, 3, 1, 1), rand(1, h, 3, 1, 1)
    inputs = (q0, k0, qm, km, v, a, c)
    g0, g1 = F.softplus(a) + 1e-3, F.softplus(c)
    grad = torch.randn(b, h, t, 64, device=device)

    ref = flash_kpa_triton(q0, k0, qm, km, v, g0, g1, precision, variant="reuse",
                           tiles=tiles, launch=launch)
    expected = (ref, *torch.autograd.grad(ref, inputs, grad, retain_graph=True))
    out = flash_kpa_joint(q0, k0, qm, km, v, g0, g1, precision, tiles=tiles, launch=launch)
    actual = (out, *torch.autograd.grad(out, inputs, grad))
    limit = {"ieee": 2e-5, "tf32": .015}[precision]
    errors = {}
    for name, x, y in zip(NAMES, actual, expected):
        assert x.shape == y.shape and x.dtype == y.dtype, (name, x.shape, y.shape)
        assert torch.isfinite(x).all(), name
        err = (x - y).abs().max().item()
        scale = y.abs().max().item()
        if not err <= limit * max(1., scale):
            raise AssertionError((precision, length, tiles, name, err, scale))
        errors[name] = err
    return errors


@unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                     "requires CUDA or the Triton interpreter")
class FlashJointTests(unittest.TestCase):
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"

    def test_default_tiles_edges(self):
        # 1: single token; 16/32: exact tile multiples; 17/33/47: ragged K and Q tails.
        for length in (1, 16, 17, 33, 47):
            with self.subTest(length=length):
                compare(self.device, length, (32, 32, 32, 16), (4, 1, 2, 1))

    def test_other_shapes(self):
        # Q tile smaller than K tile (q_start0 alignment), and a 6-tuple tile/launch.
        compare(self.device, 41, (32, 32, 16, 32), (4, 1, 2, 1))
        compare(self.device, 37, (16, 16, 64, 32, 32, 16), (4, 1, 4, 1, 2, 1))

    def test_near_distance_and_tf32(self):
        compare(self.device, 29, (32, 32, 32, 16), (4, 1, 2, 1), near=True)
        compare(self.device, 29, (32, 32, 32, 16), (4, 1, 2, 1), precision="tf32", seed=7)

    def test_rejects_bf16(self):
        x = torch.zeros(1, 1, 4, 16)
        with self.assertRaises(ValueError):
            flash_kpa_joint(x, x, x.new_zeros(1, 1, 3, 4, 16), x.new_zeros(1, 1, 3, 4, 16),
                            x.new_zeros(1, 1, 4, 64), x.new_ones(1, 1, 3, 1, 1),
                            x.new_ones(1, 1, 3, 1, 1), "bf16")


if __name__ == "__main__":
    unittest.main()
