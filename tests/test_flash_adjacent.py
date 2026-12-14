import os
import unittest
import torch
from torch.nn import functional as F

from lab.flash_adjacent import adjacent_softmax, HAS_TRITON


def check_softmax(device, t, dtype):
    torch.manual_seed(147)
    xs = [torch.randn(1, 2, t, 64, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
    y = adjacent_softmax(*xs)
    i = torch.arange(t, device=device)
    mask = (i[:, None] >= i) & (i[:, None]//64 - i//64 <= 1)
    vs = [x.detach().float().requires_grad_() for x in xs]
    ref = F.scaled_dot_product_attention(*vs, attn_mask=mask)
    dy = torch.randn_like(y)
    a = torch.autograd.grad(y, xs, dy)
    b = torch.autograd.grad(ref, vs, dy.float())
    return [((x.float()-z).norm()/z.norm()).item() for x, z in zip((y, *a), (ref, *b))]


class SoftmaxTest(unittest.TestCase):
    @unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available()),
                         "Triton required")
    def test_output_and_grads(self):
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        for t in (64, 192, 256):
            self.assertLess(max(check_softmax(device, t, torch.float32)), .00001)
        with self.assertRaises(ValueError):
            adjacent_softmax(*[torch.empty(1, 2, 129, 64)]*3)
