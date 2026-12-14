"""All-pair definition vs compressed moments, VJPs, causality and Triton."""
import os
import unittest

import torch
import torch.nn.functional as F

from lab.kpa_transport import pack, read


def dense(q, k, v, logits, fixed=False):
    t = q.size(2)
    scores = q @ k.transpose(-1, -2) / q.size(-1)**.5
    p = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
    a, b = v[..., -2:].sigmoid().unbind(-1)
    g = logits.transpose(1, 2).unsqueeze(-1).sigmoid()
    s1 = a.unsqueeze(-2)
    s2 = s1*b.unsqueeze(-2)
    s3 = s2*g
    burden = .75+.25*g if fixed else s1+s2+s3
    binding = torch.arange(1, t+1, device=q.device).view(1, 1, t, 1)*p
    weights = 3*binding*s3/(1+(binding*burden).sum(-1, keepdim=True))
    return F.pad(weights @ v[..., :-2], (0, 2)).transpose(1, 2)


def inputs(t, dtype=torch.double, device="cpu"):
    shapes = [(2, 3, t, 64)]*3 + [(2, t, 3)]
    return [torch.randn(s, dtype=dtype, device=device, requires_grad=True) for s in shapes]


def compare(fn, ref, xs, tol):
    y = fn(*xs)
    target = ref(*xs)
    delta = torch.randn_like(y)
    actual = torch.autograd.grad(y, xs, delta)
    expected = torch.autograd.grad(target, xs, delta)
    for a, b in zip((y, *actual), (target, *expected)):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def moments(q, k, v, g, fixed=False):
    out = F.scaled_dot_product_attention(q, k, pack(v), is_causal=True)
    return read(out, g, fixed=fixed)


class TransportTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(40)

    def test_definition(self):
        for t in (1, 7, 33):
            for f in (True, False):
                compare(lambda *xs: moments(*xs, f), lambda *xs: dense(*xs, f), inputs(t), 1e-11)

    def test_future_and_constant_rates(self):
        xs = inputs(9)
        y = moments(*xs)
        for grad in torch.autograd.grad(y[:, :5].sum(), xs):
            self.assertEqual(grad[:, :, 5:].count_nonzero()
                             if grad.ndim == 4 else grad[:, 5:].count_nonzero(), 0)
        with torch.no_grad():
            xs[2][..., -2:] = 0.
            torch.testing.assert_close(moments(*xs), moments(*xs, True))

    def test_prior_and_gain_equivalence(self):
        q, k, v, logits = inputs(17)
        s = q @ k.transpose(-1, -2) / 8
        s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), -torch.inf)
        a, b = v[..., -2:].sigmoid().unbind(-1)
        g = logits.transpose(1, 2).unsqueeze(-1).sigmoid()
        read_weights = (s+(a*b).log().unsqueeze(-2)).softmax(-1)
        m = s.softmax(-1) @ (a*b).unsqueeze(-1)
        first = s.softmax(-1) @ a.unsqueeze(-1)
        count = torch.arange(1, 18, dtype=q.dtype)[None, None, :, None]
        gain = 3*g*m/(1/count+first+(1+g)*m)
        self.assertTrue(((gain >= 0) & (gain <= 1)).all())
        y = gain*(read_weights @ v[..., :-2])
        torch.testing.assert_close(moments(q, k, v, logits), F.pad(y, (0, 2)).transpose(1, 2))

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1" or torch.cuda.is_available(), "Triton")
    def test_fused(self):
        from lab.flash_transport import transform, finish
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        for t in (1, 19):
            xs = inputs(t, torch.float, device)
            compare(transform, pack, xs[2:3], 1e-5)
            for mode in ("transport", "fixed", "gate", "linear", "prior"):
                z = pack(xs[2]).detach().requires_grad_()
                def ref(x, g):
                    if mode == "prior":
                        from lab.kpa_transport import prior_read
                        return prior_read(x, g)
                    if mode == "linear":
                        from lab.kpa_linear import read_sums
                        return read_sums(x, g)
                    if mode == "gate":
                        return x.transpose(1, 2)*g.sigmoid().unsqueeze(-1)
                    return read(x, g, fixed=mode == "fixed")
                compare(lambda *args: finish(*args, mode), ref, (z, xs[3]), 1e-5)
