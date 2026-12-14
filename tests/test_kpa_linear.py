import unittest

import torch

from lab.kpa_linear import recurrent, read_sums
from lab.kpa_transport import pack
from tests.test_transport import inputs, compare


def quadratic(q, k, v, g):
    scores = (4/q.size(-1))*(q.sigmoid() @ k.sigmoid().transpose(-1, -2)).tril()
    return read_sums(scores @ pack(v), g)


class LinearTest(unittest.TestCase):
    def test_grad_and_continuation(self):
        torch.manual_seed(99)
        xs = inputs(11)
        compare(lambda *xs: recurrent(*xs)[0], quadratic, xs, 1e-11)
        q, k, v, g = xs
        y1, state = recurrent(q[:, :, :3], k[:, :, :3], v[:, :, :3], g[:, :3])
        self.assertEqual(state.shape, (2, 3, 64, 64))
        y2, state2 = recurrent(q[:, :, 3:], k[:, :, 3:], v[:, :, 3:], g[:, 3:], state)
        self.assertEqual(state.shape, state2.shape)
        torch.testing.assert_close(torch.cat((y1, y2), dim=1), quadratic(*xs))

    def test_reference_modules_and_control_weights(self):
        from lab.model import ModelConfig
        from lab.kpa_transport import TransportAttention
        from lab.plugins.v3_iso_ablations import QueryGatedAbstentionAttention
        cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=7)
        src = QueryGatedAbstentionAttention(cfg)
        x = torch.randn(2, 7, 128)
        torch.testing.assert_close(TransportAttention(src, "gate")(x), src(x))
        for mode in ("transport", "prior", "fixed", "linear", "linear_prior"):
            layer = TransportAttention(src, mode)
            self.assertEqual(set(layer.parameters()), set(src.parameters()))
            y = layer(x)
            self.assertEqual(y.shape, x.shape)
            grads = torch.autograd.grad(y.square().mean(), tuple(layer.parameters()))
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_collision(self):
        from scripts.kpa_selectivity import collision
        q = torch.tensor([1., -1.]*32, dtype=torch.float64)
        k = torch.stack([q, -q, -q, -q])
        p = (q @ k.T / 8).softmax(-1)
        w = q.sigmoid() @ k.sigmoid().T
        expected = collision(4)
        self.assertAlmostEqual(p[0].item(), expected['sdpa'])
        self.assertAlmostEqual((w[0]/w.sum()).item(), expected['linear'])
