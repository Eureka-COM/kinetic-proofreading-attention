"""Triton fusion of the matched sigmoid control with SDPA output and adjoint."""
import torch
import triton
import triton.language as tl


@triton.jit
def _term(Q, W, S, idx, h, t, valid, center, j: tl.constexpr):
    q = tl.load(Q + idx + 16*(j+1), valid[:, None], 0.).to(tl.float32)
    r = tl.sum(q*q, axis=1) * .0625 - center
    w = tl.load(W + h*3 + j) + tl.load(S + t*3 + j, valid, 0.)
    return q, r, w


@triton.jit
def _kernel(Q, Y, W, B, S, A, OUT, DY, DQ, PARTS, center, T, H, YB, YH, YT,
            BACK: tl.constexpr, BLOCK: tl.constexpr):
    bh = tl.program_id(1)
    h = bh % H
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = t < T
    idx = (bh*T+t)[:, None]*64 + tl.arange(0, 16)[None, :]
    q1, r1, w1 = _term(Q, W, S, idx, h, t, valid, center, 0)
    q2, r2, w2 = _term(Q, W, S, idx, h, t, valid, center, 1)
    q3, r3, w3 = _term(Q, W, S, idx, h, t, valid, center, 2)
    bias = tl.load(B + h) + tl.load(A + t, valid, 0.)
    gain = tl.sigmoid(bias + (w1*r1 + w2*r2 + w3*r3))
    col = tl.arange(0, 64)[None, :]
    yi = (bh//H * YB + h*YH + t*YT)[:, None] + col
    oi = (((bh//H*T+t)*H+h)*64)[:, None] + col
    y = tl.load(Y + yi, valid[:, None], 0.).to(tl.float32)
    if not BACK:
        tl.store(OUT + oi, y * gain[:, None], valid[:, None])
    else:
        dy = tl.load(DY + oi, valid[:, None], 0.).to(tl.float32)
        tl.store(OUT + yi, dy * gain[:, None], valid[:, None])
        dz = tl.sum(dy*y, axis=1) * gain * (1.-gain)
        p = (bh*tl.num_programs(0) + tl.program_id(0))*4
        tl.store(PARTS + p, tl.sum(dz*r1, axis=0))
        tl.store(PARTS + p+1, tl.sum(dz*r2, axis=0))
        tl.store(PARTS + p+2, tl.sum(dz*r3, axis=0))
        tl.store(PARTS + p+3, tl.sum(dz, axis=0))
        tl.store(DQ + idx, 0., valid[:, None])
        tl.store(DQ + idx+16, q1*(dz*w1*.125)[:, None], valid[:, None])
        tl.store(DQ + idx+32, q2*(dz*w2*.125)[:, None], valid[:, None])
        tl.store(DQ + idx+48, q3*(dz*w3*.125)[:, None], valid[:, None])


class _Tangent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, y, w, b, slope, offset, center):
        n, h, t, d = q.shape
        out = y.new_empty(n, t, h, d)
        ctx.grid = (triton.cdiv(t, 32), n*h)
        ctx.center = center
        _kernel[ctx.grid](q, y, w, b, slope, offset, out, None, None, None, center,
                          t, h, *y.stride()[:3], False, 32, num_warps=2)
        ctx.save_for_backward(q, y, w, b, slope, offset)
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        q, y, w, b, slope, offset = ctx.saved_tensors
        n, h, t, _ = q.shape
        dq, dy = torch.empty_like(q), torch.empty_like(y)
        parts = w.new_empty(n, h, ctx.grid[0], 4)
        _kernel[ctx.grid](q, y, w, b, slope, offset, dy, grad.transpose(1, 2).contiguous(), dq,
                          parts, ctx.center, t, h, *y.stride()[:3], True, 32, num_warps=2)
        p = parts.sum((0, 2))
        return dq, dy, p[:, :3].reshape_as(w), p[:, 3:].reshape_as(b), None, None, None


def fused_tangent(q, y, w, b, slope, offset, center):
    n, h, t, d = q.shape
    params = (w, b, slope, offset)
    if (min(n, h, t) <= 0 or d != 64 or q.shape != y.shape or q.dtype != y.dtype
            or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or any(x.device != q.device for x in (y, *params))
            or any(x.dtype != torch.float32 for x in params)
            or w.shape != (1, h, 1, 3) or b.shape != (1, h, 1, 1)
            or slope.shape != (1, 1, t, 3) or offset.shape != (1, 1, t, 1)
            or slope.requires_grad or offset.requires_grad):
        raise ValueError("Expected 64-wide Q/read, FP32 parameters and fixed position buffers")
    if not (y.is_contiguous() or y.transpose(1, 2).is_contiguous()):
        y = y.contiguous()
    return _Tangent.apply(q.contiguous(), y, *(x.contiguous() for x in params), center)
