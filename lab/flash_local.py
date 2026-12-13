"""Fuse token-local kinetic gain with SDPA output scaling and its adjoint."""
import torch
import triton
import triton.language as tl

from lab.flash_kpa import _tl_binding, _tl_sigmoid


@triton.jit
def _pair(Q, K, idx, valid, ZERO: tl.constexpr):
    q = tl.load(Q + idx, valid[:, None], 0.).to(tl.float32)
    if ZERO:
        k = tl.full(q.shape, 0., tl.float32)
        dot = tl.full(valid.shape, 0., tl.float32)
    else:
        k = tl.load(K + idx, valid[:, None], 0.).to(tl.float32)
        dot = tl.sum(q*k, axis=1) * 0.25
    return q, k, dot


@triton.jit
def _stage(Q, K, idx, valid, A, C, h, ZERO: tl.constexpr):
    q, k, dot = _pair(Q, K, idx, valid, ZERO)
    dist = tl.sum((q-k)*(q-k), axis=1) * 0.0625
    on = _tl_binding(dot, True) + 1.e-4
    coef = tl.load(C + h)
    off = tl.load(A + h) + coef * dist
    inv = 1. / (on + off)
    return q, k, dot, dist, on, off, inv, coef


@triton.jit
def _reverse(DQ, DK, P, idx, valid, p, ds, dl, prev, cur, q, k, dot, dist,
             on, off, inv, coef, ZERO: tl.constexpr):
    ds = ds + dl * inv
    de = ds * prev
    doff = -(de * on + dl * cur) * inv * inv
    tl.store(P + p, tl.sum(doff, axis=0))
    tl.store(P + p + 3, tl.sum(doff * dist, axis=0))
    diff = (doff * coef * .125)[:, None] * (q-k)
    if ZERO:
        tl.store(DQ + idx, diff, valid[:, None])
    else:
        don = (de * off - dl * cur) * inv * inv
        ddot = (don * _tl_sigmoid(dot) * .25)[:, None]
        tl.store(DQ + idx, ddot * k + diff, valid[:, None])
        tl.store(DK + idx, ddot * q - diff, valid[:, None])
    return ds * on * inv


@triton.jit
def _kernel(Q, K, Y, A, C, OUT, DY, DQ, DK, P, T, H, YB, YH, YT,
            BACK: tl.constexpr, ZERO: tl.constexpr, BLOCK: tl.constexpr):
    bh = tl.program_id(1)
    h = bh % H
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = t < T
    idx = ((bh*T+t)*64)[:, None] + tl.arange(0, 16)[None, :]
    if ZERO:
        bind = tl.full((BLOCK,), 0.6931471805599453, tl.float32)
    else:
        q0, k0, dot0 = _pair(Q, K, idx, valid, ZERO)
        bind = _tl_binding(dot0, True)
    q1, k1, d1, r1, a1, b1, i1, c1 = _stage(Q, K, idx+16, valid, A, C, h*3, ZERO)
    q2, k2, d2, r2, a2, b2, i2, c2 = _stage(Q, K, idx+32, valid, A, C, h*3+1, ZERO)
    q3, k3, d3, r3, a3, b3, i3, c3 = _stage(Q, K, idx+48, valid, A, C, h*3+2, ZERO)
    s1 = a1*i1
    s2 = s1*a2*i2
    s3 = s2*a3*i3
    load = s1*i1 + s2*i2 + s3*i3
    prior = 1. / (t.to(tl.float32)+1.)
    inv = 1. / (prior + bind*load)
    gain = bind * s3 * inv
    col = tl.arange(0, 64)[None, :]
    yidx = (bh//H * YB + h*YH + t*YT)[:, None] + col
    # Write the scaled result in [B,T,H,64] order for the output projection.
    outidx = (((bh//H*T+t)*H+h)*64)[:, None] + col
    y = tl.load(Y + yidx, valid[:, None], 0.).to(tl.float32)
    if not BACK:
        tl.store(OUT + outidx, y * gain[:, None], valid[:, None])
    else:
        grad = tl.load(DY + outidx, valid[:, None], 0.).to(tl.float32)
        tl.store(OUT + yidx, grad * gain[:, None], valid[:, None])
        dg = tl.sum(grad * y, axis=1)
        ds = dg * bind * inv
        dl = -ds * gain
        p = (bh*tl.num_programs(0) + tl.program_id(0))*6
        ds2 = _reverse(DQ, DK, P, idx+48, valid, p+2, ds, dl, s2, s3,
                       q3, k3, d3, r3, a3, b3, i3, c3, ZERO)
        ds1 = _reverse(DQ, DK, P, idx+32, valid, p+1, ds2, dl, s1, s2,
                       q2, k2, d2, r2, a2, b2, i2, c2, ZERO)
        _reverse(DQ, DK, P, idx+16, valid, p, ds1, dl, 1., s1,
                 q1, k1, d1, r1, a1, b1, i1, c1, ZERO)
        if ZERO:
            tl.store(DQ + idx, 0., valid[:, None])
        else:
            db = (dg * s3 * prior * inv * inv * _tl_sigmoid(dot0) * .25)[:, None]
            tl.store(DQ + idx, db * k0, valid[:, None])
            tl.store(DK + idx, db * q0, valid[:, None])


_BLOCK = 32


class _Gain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, y, a, c, zero):
        b, h, t, d = q.shape
        out = y.new_empty((b, t, h, d))
        ctx.grid = (triton.cdiv(t, _BLOCK), b*h)
        ctx.zero = zero
        _kernel[ctx.grid](q, k, y, a, c, out, None, None, None, None, t, h,
                          *y.stride()[:3], False, zero, _BLOCK, num_warps=2)
        ctx.save_for_backward(q, k, y, a, c)
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        q, k, y, a, c = ctx.saved_tensors
        b, h, t, _ = q.shape
        dq = torch.empty_like(q)
        dk = None if ctx.zero else torch.empty_like(k)
        dy = torch.empty_like(y)
        parts = a.new_empty(b, h, ctx.grid[0], 2, 3)
        _kernel[ctx.grid](q, k, y, a, c, dy, grad.transpose(1, 2).contiguous(), dq, dk, parts,
                          t, h, *y.stride()[:3], True, ctx.zero, _BLOCK, num_warps=2)
        da, dc = parts.sum((0, 2)).unbind(1)
        return dq, dk, dy, da.reshape_as(a), dc.reshape_as(c), None


def fused_gain(q, k, y, a, c, mode):
    if mode not in ("self", "norm"):
        raise ValueError(mode)
    b, h, t, d = q.shape
    if (min(b, h, t) <= 0 or d != 64 or q.shape != k.shape or y.shape != q.shape
            or a.shape != (1, h, 1, 3) or c.shape != a.shape
            or any(z.device != q.device for z in (k, y, a, c))
            or a.dtype != torch.float32 or c.dtype != torch.float32
            or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or k.dtype != q.dtype or y.dtype != q.dtype):
        raise ValueError("Expected matching 64-wide Q/K/read and FP32 kinetic rates")
    if not (y.is_contiguous() or y.transpose(1, 2).is_contiguous()):
        y = y.contiguous()
    return _Gain.apply(q.contiguous(), k.contiguous(), y, a.contiguous(), c.contiguous(), mode == "norm")
