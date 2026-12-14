"""Reference for block compression of an existing three-stage KPA checkpoint."""
import torch
from torch.nn import functional as F

from lab.kpa_controls import flux_terms
from lab.model import apply_rope


def block_read(q, k, v, g0, g1, *, width, keep, route="flux", compress=True):
    """B,H,T,4,D queries/keys. Summaries are eligible only after a block ends.

    Each query reads its own partial block exactly and refines up to 'keep'
    previous blocks. Gather is for checking semantics, not a fast GPU kernel.
    """
    b, h, t, _, d = q.shape
    if width < 1 or keep < 0 or route not in ("flux", "recent"):
        raise ValueError((width, keep, route))
    n = t//width
    count = min(n, keep)
    pos = torch.arange(t, device=q.device)
    current = pos//width
    past = torch.arange(n, device=q.device)
    valid = past[None, :] < current[:, None]
    q2 = q[..., 1:, :].square().mean(-1).unsqueeze(3)

    def rates(keys, k2):
        dot = (q.unsqueeze(3)*keys).sum(-1)
        dist = (q2+k2-(2/d)*dot[..., 1:]).clamp_min(0)
        u, load = flux_terms(dot/d**.5, dist, g0.unsqueeze(2), g1.unsqueeze(2))
        return u.squeeze(-1), load.squeeze(-1)

    def means(x):
        return x[:, :, :n*width].unflatten(2, (n, width)).mean(3)

    blocks = current[None, None, :, None].expand(b, h, t, 1)
    if n and (compress or count):
        key2 = means(k[..., 1:, :].square().mean(-1))
        u, load = rates(means(k).unsqueeze(2), key2.unsqueeze(2))
        selected = torch.zeros_like(u, dtype=torch.bool)
        if count:
            score = u if route == "flux" else past.to(u).expand_as(u)
            idx = score.masked_fill(~valid, -torch.inf).topk(count, dim=-1).indices
            selected.scatter_(-1, idx, True)
            blocks = torch.cat((blocks, idx.masked_fill(idx >= blocks, -1)), -1)
        if compress:
            tail = valid & ~selected
            numerator = (u*tail) @ means(v)*width
            denominator = (load*tail).sum(-1, keepdim=True)*width
    cols = (blocks.unsqueeze(-1)*width+torch.arange(width, device=q.device)).flatten(-2)
    mask = (cols >= 0) & (cols <= pos[:, None])
    cols = cols.clamp(0, t-1)
    batch = torch.arange(b, device=q.device)[:, None, None, None]
    head = torch.arange(h, device=q.device)[None, :, None, None]
    keys = k[batch, head, cols]
    u, load = rates(keys, keys[..., 1:, :].square().mean(-1))
    num = ((u*mask).unsqueeze(-1)*v[batch, head, cols]).sum(3)
    den = 1+(load*mask).sum(-1, keepdim=True)
    if n and compress:
        num = num+numerator
        den = den+denominator
    return num/den


def attention(module, x, **kwargs):
    """Reference adapter for partial-RoPE ControlledAttention in KPA mode."""
    b, t, w = x.shape
    q, k, v = module.qkv(x).view(b, t, 3, module.heads, -1).transpose(1, 3).unbind(2)
    def rotate(z):
        z = z.unflatten(-1, (4, -1))
        first = apply_rope(z[..., 0, :], module.cos, module.sin)
        return torch.cat((first.unsqueeze(-2), z[..., 1:, :]), -2)
    y = block_read(rotate(q), rotate(k), v, F.softplus(module.g0)+.001,
                   F.softplus(module.g1), **kwargs)
    return module.proj(y.transpose(1, 2).reshape(b, t, w))
