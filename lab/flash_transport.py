"""Linear-work preparation and readout around PyTorch's fused SDPA."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, Y, DY, N, BACK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)*B + tl.arange(0, B)
    d = tl.arange(0, 64)
    idx = i[:, None]*64+d[None, :]
    ok = i < N
    x = tl.load(X+idx, ok[:, None], 0.).to(tl.float32)
    a = tl.sigmoid(tl.load(X+i*64+62, ok, 0.).to(tl.float32))
    b = tl.sigmoid(tl.load(X+i*64+63, ok, 0.).to(tl.float32))
    m = a*b
    if BACK:
        dy = tl.load(DY+idx, ok[:, None], 0.).to(tl.float32)
        dm = tl.sum(tl.where(d[None, :] < 62, x*dy, 0.), 1)
        dm += tl.load(DY+i*64+63, ok, 0.).to(tl.float32)
        da = (tl.load(DY+i*64+62, ok, 0.).to(tl.float32)+b*dm)*a*(1.-a)
        db = dm*m*(1.-b)
        y = tl.where(d[None, :] < 62, dy*m[:, None],
                     tl.where(d[None, :] == 62, da[:, None], db[:, None]))
    else:
        y = tl.where(d[None, :] < 62, x*m[:, None],
                     tl.where(d[None, :] == 62, a[:, None], m[:, None]))
    tl.store(Y+idx, y, ok[:, None])


@triton.jit
def _read(Z, G, Y, DY, DG, N, T: tl.constexpr, H: tl.constexpr, MODE: tl.constexpr,
          BACK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)*B + tl.arange(0, B)
    d = tl.arange(0, 64)
    ok = i < N
    t = i % T
    j = (i // (T*H)*T+t)*H+(i // T)%H
    src = i[:, None]*64+d[None, :]
    dst = j[:, None]*64+d[None, :]
    g = tl.sigmoid(tl.load(G+j, ok, 0.).to(tl.float32))
    if MODE == 0:
        scale = g
    elif MODE == 4:
        m = tl.load(Z+i*64+63, ok, 0.).to(tl.float32)
        inv = 1./(m+1.e-8)
        scale = g*inv
    else:
        if MODE == 1 or MODE == 3:
            a = tl.load(Z+i*64+62, ok, 0.).to(tl.float32)
            m = tl.load(Z+i*64+63, ok, 0.).to(tl.float32)
        else:
            a = 0.5
            m = 0.25
        if MODE == 3:
            inv = 1./(1.+a+(1.+g)*m)
        else:
            inv = 1./(1./(1.+t)+a+(1.+g)*m)
        scale = 3.*g*inv
    z = tl.load(Z+src, ok[:, None], 0.).to(tl.float32)
    if BACK:
        dy = tl.load(DY+dst, ok[:, None], 0.).to(tl.float32)
        dz = dy*scale[:, None]
        if MODE == 0:
            dg = tl.sum(dy*z, 1)
        elif MODE == 4:
            ds = tl.sum(tl.where(d[None, :] < 62, dy*z, 0.), 1)
            dg = ds*inv
            dm = -ds*scale*inv
            dz = tl.where(d[None, :] < 62, dz, tl.where(d[None, :] == 62, 0., dm[:, None]))
        else:
            ds = tl.sum(tl.where(d[None, :] < 62, dy*z, 0.), 1)
            dg = ds*(3.-scale*m)*inv
            if MODE == 1 or MODE == 3:
                da = -ds*scale*inv
                dm = da*(1.+g)
                dz = tl.where(d[None, :] < 62, dz,
                              tl.where(d[None, :] == 62, da[:, None], dm[:, None]))
            else:
                dz = tl.where(d[None, :] < 62, dz, 0.)
        tl.store(DG+j, dg*g*(1.-g), ok)
        tl.store(Y+src, dz, ok[:, None])
    else:
        y = z*scale[:, None]
        if MODE != 0:
            y = tl.where(d[None, :] < 62, y, 0.)
        tl.store(Y+dst, y, ok[:, None])


def _grid(x):
    if (x.ndim != 4 or x.size(-1) != 64 or not x.is_contiguous() or
            x.numel() >= 2**31 or x.numel() == 0 or x.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("expected contiguous B,H,T,64 FP32/BF16")
    return (triton.cdiv(x.numel()//64, 16),)


class _Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        out = torch.empty_like(v)
        _pack[_grid(v)](v, out, None, v.numel()//64, False, 16)
        ctx.save_for_backward(v)
        return out

    @staticmethod
    def backward(ctx, dy):
        v, = ctx.saved_tensors
        dv = torch.empty_like(v)
        _pack[_grid(v)](v, dv, dy.contiguous(), v.numel()//64, True, 16)
        return dv


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, g, mode):
        b, h, t, _ = z.shape
        if (g.shape != (b, t, h) or g.dtype != z.dtype or g.device != z.device
                or not g.is_contiguous()):
            raise ValueError("expected matching contiguous B,T,H gate")
        out = z.new_empty(b, t, h, 64)
        ctx.meta = (b*h*t, t, h, mode)
        _read[_grid(z)](z, g, out, None, None, *ctx.meta, False, 16)
        ctx.save_for_backward(z, g)
        return out

    @staticmethod
    def backward(ctx, dy):
        z, g = ctx.saved_tensors
        dz, dg = torch.empty_like(z), torch.empty_like(g)
        _read[_grid(z)](z, g, dz, dy.contiguous(), dg, *ctx.meta, True, 16)
        return dz, dg, None


def transform(v):
    return _Pack.apply(v)


def finish(z, logits, mode):
    return _Read.apply(z.contiguous(), logits, ('gate', 'transport', 'fixed', 'linear', 'prior').index(mode))
