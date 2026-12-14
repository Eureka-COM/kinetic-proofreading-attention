import unittest
import torch

from lab.kpa_blocks import block_read
from lab.kpa_controls import pair_terms


def dense(q, k, v, a, b):
    u, l = pair_terms(q, k, a, b)
    return (u @ v)/(1+l.sum(-1, keepdim=True))


class BlockTests(unittest.TestCase):
    def test_full_gradients_and_prefixes(self):
        torch.manual_seed(53)
        for t in (1, 5, 16, 23):
            shapes = [(2, 3, t, 4, 4)]*2+[(2, 3, t, 16)]+[(1, 3, 1, 3)]*2
            xs = [torch.rand(s, dtype=torch.double, requires_grad=True) for s in shapes]
            y = block_read(*xs, width=4, keep=t)
            ref = dense(*xs)
            delta = torch.randn_like(ref)
            torch.testing.assert_close(y, ref)
            for a, b in zip(torch.autograd.grad(y, xs, delta), torch.autograd.grad(ref, xs, delta)):
                torch.testing.assert_close(a, b)
            for route in ("flux", "recent"):
                z = block_read(*xs, width=4, keep=1, route=route)
                for end in (1, min(4, t), max(1, t-3)):
                    args = [x[:, :, :end] for x in xs[:3]] + xs[3:]
                    torch.testing.assert_close(z[:, :, :end], block_read(*args, width=4, keep=1, route=route))

    def test_constant_blocks_are_exact(self):
        torch.manual_seed(8)
        q = torch.randn(1, 1, 20, 4, 4)
        k = torch.randn(1, 1, 5, 4, 4).repeat_interleave(4, dim=2)
        v = torch.randn(1, 1, 20, 16)
        a = torch.ones(1, 1, 1, 3)
        xs = q, k, v, a, a
        torch.testing.assert_close(block_read(*xs, width=4, keep=0), dense(*xs))
