"""Fuse RoPE and layout conversion for projected KPA heads, including the inverse VJP."""
import torch

from lab.flash_kpa import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _storage(x, BF16: tl.constexpr):
        if BF16:
            return x.to(tl.bfloat16).to(tl.float32)
        else:
            return x.to(tl.float32)

    @triton.jit
    def _rotate(x, c, s, BF16: tl.constexpr):
        # Match eager BF16 rounding of each product before addition.
        even, odd = tl.split(x)
        a = _storage(even*c, BF16) - _storage(odd*s, BF16)
        b = _storage(even*s, BF16) + _storage(odd*c, BF16)
        return tl.join(_storage(a, BF16), _storage(b, BF16))

    @triton.jit
    def _layout(X, C, S, Q, K, V, N, H: tl.constexpr, T: tl.constexpr, PAIRS: tl.constexpr,
                BF16: tl.constexpr, BACK: tl.constexpr, BLOCK: tl.constexpr):
        rows = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
        valid = rows < N
        pos = rows % T
        head = (rows // T) % H
        batch = rows // (T*H)
        pair = tl.arange(0, 32)
        tab = pos[:, None]*PAIRS + pair[None, :]
        active = valid[:, None] & (pair[None, :] < PAIRS)
        c = _storage(tl.load(C+tab, mask=active, other=1.), BF16)
        s = _storage(tl.load(S+tab, mask=active, other=0.), BF16)
        d = tl.arange(0, 64)[None, :]
        flat = rows[:, None]*64 + d
        packed = ((batch*T + pos)*(3*H)+head)[:, None]*64 + d
        if BACK:
            s = -s
            q = tl.load(Q+flat, mask=valid[:, None], other=0.)
            k = tl.load(K+flat, mask=valid[:, None], other=0.)
            v = tl.load(V+flat, mask=valid[:, None], other=0.)
        else:
            q = tl.load(X+packed, mask=valid[:, None], other=0.)
            k = tl.load(X+packed+64*H, mask=valid[:, None], other=0.)
            v = tl.load(X+packed+128*H, mask=valid[:, None], other=0.)
        rq = _rotate(tl.reshape(_storage(q, BF16), (BLOCK, 32, 2)), c, s, BF16)
        rk = _rotate(tl.reshape(_storage(k, BF16), (BLOCK, 32, 2)), c, s, BF16)
        if BACK:
            tl.store(X+packed, tl.reshape(rq, (BLOCK, 64)), mask=valid[:, None])
            tl.store(X+packed+64*H, tl.reshape(rk, (BLOCK, 64)), mask=valid[:, None])
            tl.store(X+packed+128*H, v, mask=valid[:, None])
        else:
            tl.store(Q+flat, tl.reshape(rq, (BLOCK, 64)), mask=valid[:, None])
            tl.store(K+flat, tl.reshape(rk, (BLOCK, 64)), mask=valid[:, None])
            tl.store(V+flat, v, mask=valid[:, None])


def _launch(x, c, s, q, k, v, back):
    b, t, _, h, _ = x.shape
    n = b*t*h
    _layout[(triton.cdiv(n, 8),)](x, c, s, q, k, v, n, H=h, T=t, PAIRS=c.size(-1),
                                  BF16=x.dtype == torch.bfloat16, BACK=back, BLOCK=8,
                                  enable_fp_fusion=False, num_warps=4)


class _Layout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, s, fp32):
        b, t, _, h, d = x.shape
        heads = tuple(x.new_empty((b, h, t, d), dtype=torch.float32 if fp32 else x.dtype)
                      for _ in range(3))
        _launch(x, c, s, *heads, False)
        ctx.save_for_backward(c, s)
        ctx.meta = (x.shape, x.dtype)
        return heads

    @staticmethod
    def backward(ctx, dq, dk, dv):
        c, s = ctx.saved_tensors
        shape, dtype = ctx.meta
        dx = dq.new_empty(shape, dtype=dtype)
        _launch(dx, c, s, dq.contiguous(), dk.contiguous(), dv.contiguous(), True)
        return dx, None, None, None


def project_heads(x, c, s, *, fp32=False):
    """Transform contiguous B,T,3,H,64 projections into three B,H,T,64 arrays."""
    if not HAS_TRITON:
        raise RuntimeError("Fused projection layout requires Triton")
    if (x.ndim != 5 or x.size(2) != 3 or x.size(-1) != 64 or min(x.shape) <= 0
            or x.dtype not in (torch.bfloat16, torch.float32)
            or x.numel() >= 2**31 or not x.is_contiguous()):
        raise ValueError("expected contiguous BF16/FP32 projected heads")
    if (c.shape != s.shape or c.ndim != 2 or c.size(1) not in (8, 32) or c.size(0) < x.size(1)
            or any(z.device != x.device or not z.is_contiguous() or z.requires_grad
                   or z.dtype != torch.float32 for z in (c, s))):
        raise ValueError("invalid fixed RoPE tables")
    return _Layout.apply(x, c, s, fp32)
