import os
import unittest

import torch

from lab.flash_kpa import HAS_TRITON
from lab.flash_kpa_rope import project_heads
from lab.model import apply_rope, precompute_rope


def layout_check(length, width, device, dtype, fp32):
    torch.manual_seed(133)
    x = torch.randn(2, length, 3, 3, 64, device=device, dtype=dtype, requires_grad=True)
    c, s = [z.to(device) for z in precompute_rope(width, length+8)]
    q, k, v = x.transpose(1, 3).unbind(2)
    def rotate(y):
        return torch.cat([apply_rope(y[..., :width], c, s), y[..., width:]], -1)
    ref = (rotate(q), rotate(k), v)
    if fp32:
        ref = tuple(y.float() for y in ref)
    actual = project_heads(x, c, s, fp32=fp32)
    dy = tuple(torch.randn_like(z) for z in actual)
    expected = (*ref, *torch.autograd.grad(ref, x, dy))
    outputs = (*actual, *torch.autograd.grad(actual, x, dy))
    for y, z in zip(expected, outputs):
        torch.testing.assert_close(y, z, rtol=0, atol=0)
    return [int((y != z).sum()) for y, z in zip(expected, outputs)]


@unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                     "requires CUDA or Triton interpreter")
class LayoutTests(unittest.TestCase):
    def test_projection(self):
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        for width in (16, 64):
            layout_check(17, width, device, torch.float32, True)
            if device == "cuda":  # The NumPy interpreter truncates BF16 stores.
                for fp32 in (True, False):
                    layout_check(513, width, device, torch.bfloat16, fp32)

    def test_joint_gradients(self):
        from lab.kpa_controls import ControlledAttention
        from lab.model import ModelConfig

        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        torch.manual_seed(84)
        layer = ControlledAttention(ModelConfig(d_model=128, n_heads=2), "kpa").to(device)
        x = torch.randn(2, 53, 128, device=device, requires_grad=True)
        inputs = (x, *layer.parameters())
        dy = torch.randn_like(x)
        ref = layer(x)
        gradients = torch.autograd.grad(ref, inputs, dy)
        layer.flash_variant = "reuse"
        layer.flash_tiles = (32, 32, 32, 16)
        layer.flash_launch = (4, 1, 2, 1)
        layer.flash_dot_prec = "ieee"
        layer.flash_direct = True
        layer.flash_joint = True
        layer.flash_layout = "fp32"
        out = layer(x)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=3e-6)
        for a, b in zip(torch.autograd.grad(out, inputs, dy), gradients):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)
