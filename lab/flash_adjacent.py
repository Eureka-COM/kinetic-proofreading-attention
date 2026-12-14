"""Softmax control for adjacent-block KPA, with the same aligned 64-token support.

This optional benchmark kernel handles complete blocks and head size 64 only.
"""
import torch
from lab.flash_kpa import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _matmul(a, b, BF: tl.constexpr):
        if BF:
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16))
        else:
            return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")

    @triton.jit
    def _adjacent(Q, K, V, Y, LSE, DY, DQ, DK, DV, T: tl.constexpr,
                  BF: tl.constexpr, MODE: tl.constexpr):
        # MODE 0 and 1 own a query block and its visible keys. MODE 2 owns
        # a key block and the current and following query blocks.
        start = tl.program_id(0)*64
        head = tl.program_id(1)*T
        d = tl.arange(0, 64)
        if MODE == 2:
            qi = start+tl.arange(0, 128)
            ki = start+tl.arange(0, 64)
        else:
            qi = start+tl.arange(0, 64)
            ki = start-64+tl.arange(0, 128)
        qpos = (head+qi[:, None])*64+d[None, :]
        kpos = (head+ki[:, None])*64+d[None, :]
        q = tl.load(Q+qpos, qi[:, None] < T, 0.)
        k = tl.load(K+kpos, ki[:, None] >= 0, 0.)
        v = tl.load(V+kpos, ki[:, None] >= 0, 0.)
        valid = (qi[:, None] >= ki[None, :]) & (ki[None, :] >= 0) & (qi[:, None] < T)
        s = tl.where(valid, _matmul(q, tl.trans(k), BF)*0.125, -float("inf"))
        if MODE == 0:
            high = tl.max(s, 1)
            p = tl.exp(s-high[:, None])
            z = tl.sum(p, 1)
            out = _matmul(p/z[:, None], v, BF)
            tl.store(Y+qpos, out)
            tl.store(LSE+head+qi, high+tl.log(z))
        else:
            lse = tl.load(LSE+head+qi, qi < T, 0.)
            p = tl.exp(s-lse[:, None])
            dy = tl.load(DY+qpos, qi[:, None] < T, 0.)
            y = tl.load(Y+qpos, qi[:, None] < T, 0.)
            row = tl.sum(dy.to(tl.float32)*y.to(tl.float32), 1)
            ds = p*(_matmul(dy, tl.trans(v), BF)-row[:, None])*0.125
            if MODE == 1:
                tl.store(DQ+qpos, _matmul(ds, k, BF))
            else:
                tl.store(DK+kpos, _matmul(tl.trans(ds), q, BF))
                tl.store(DV+kpos, _matmul(tl.trans(p), dy, BF))


class _Adjacent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        b, h, t, d = q.shape
        y = torch.empty_like(v)
        lse = v.new_empty((b, h, t), dtype=torch.float32)
        ctx.grid = (t//64, b*h)
        ctx.meta = (t, v.dtype == torch.bfloat16)
        _adjacent[ctx.grid](q, k, v, y, lse, None, None, None, None, *ctx.meta, 0)
        ctx.save_for_backward(q, k, v, y, lse)
        return y

    @staticmethod
    def backward(ctx, dy):
        args = ctx.saved_tensors
        dq, dk, dv = (torch.empty_like(x) for x in args[:3])
        dy = dy.contiguous()
        for mode in (1, 2):
            _adjacent[ctx.grid](*args, dy, dq, dk, dv, *ctx.meta, mode)
        return dq, dk, dv


def adjacent_softmax(q, k, v):
    if not HAS_TRITON:
        raise RuntimeError("Triton is required")
    if (q.ndim != 4 or q.size(-1) != 64 or q.size(2) % 64 or q.numel() >= 2**31 or not q.numel()
            or q.dtype not in (torch.float32, torch.bfloat16) or
            any(x.shape != q.shape or x.dtype != q.dtype or x.device != q.device
                or not x.is_contiguous() for x in (q, k, v))):
        raise ValueError("expected contiguous B,H,T,64 FP32/BF16 tensors with T divisible by 64")
    return _Adjacent.apply(q, k, v)
