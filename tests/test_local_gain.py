import os
import unittest

import torch

from lab.flash_kpa import HAS_TRITON
from lab.kpa_controls import pair_terms
from lab.kpa_local import LocalGainAttention, TangentAttention, local_gain
from lab.model import ModelConfig


def parity(mode, device, dtype, t=73):
    torch.manual_seed(911)
    cfg = ModelConfig(d_model=128, n_heads=2, max_seq_len=t)
    if mode == "tangent":
        m = TangentAttention(cfg)
        with torch.no_grad():
            m.g0.uniform_(-.5, .5)
            m.g1.uniform_(-.5, .5)
    else:
        m = LocalGainAttention(cfg, mode)
    m.to(device)
    x = torch.randn(2, t, 128, device=device, requires_grad=True)
    args = (x, *m.parameters())
    grad = torch.randn_like(x)
    def run(fused):
        m.use_fused_gain = fused
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            y = m(x)
        return (y, *torch.autograd.grad(y, args, grad))
    ref, actual = run(False), run(True)
    errors = {}
    for tag, z, r in zip(("out", "dx", *dict(m.named_parameters())), actual, ref):
        error = (z.float()-r.float()).abs().max().item()
        limit = 3e-5 if dtype == torch.float32 else .02
        if not error <= limit * max(1., r.abs().max().item()):
            raise AssertionError((mode, tag, error, r.abs().max().item()))
        errors[tag] = error
    return errors


class GainTests(unittest.TestCase):
    def test_identical_keys(self):
        q = torch.randn(2, 2, 17, 4, 16, dtype=torch.float64)
        a, c = torch.rand(2, 1, 2, 1, 3, dtype=q.dtype)
        n = torch.arange(1, 18, dtype=q.dtype)[None, None, :, None]
        for mode in ("self", "norm", "mean"):
            k = torch.randn_like(q[:, :, :1]).expand_as(q)
            if mode == "norm":
                k = torch.zeros_like(q)
            u, load = pair_terms(q, k, a, c)
            ref = u.sum(-1, keepdim=True) / (1.+load.sum(-1, keepdim=True))
            torch.testing.assert_close(local_gain(q, k, n, a, c, mode), ref)

    def test_causal(self):
        x = torch.randn(2, 13, 128)
        for mode in ("self", "norm", "mean"):
            m = LocalGainAttention(ModelConfig(d_model=128, n_heads=2), mode)
            torch.testing.assert_close(m(x)[:, :5], m(x[:, :5]))

    @unittest.skipUnless(HAS_TRITON and (os.getenv("TRITON_INTERPRET") == "1"
                         or torch.cuda.is_available()), "requires Triton and CUDA or interpreter")
    def test_fused(self):
        dev = torch.device("cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda")
        for mode in ("self", "norm", "tangent"):
            for t in (1, 31, 73):
                parity(mode, dev, torch.float32, t)
