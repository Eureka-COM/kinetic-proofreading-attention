"""Three checkpoints with source-local first two stages and a query-local third.

This is a different attention rule from all-pairs KPA. It uses one causal SDPA
or a linear recurrence and two scalar moments per head. The last two output coordinates are reserved.
"""
import torch
from torch import nn
import torch.nn.functional as F

from lab.model import apply_rope


def pack(v):
    a, b = v[..., -2:].sigmoid().split(1, dim=-1)
    mass = a*b
    return torch.cat((mass*v[..., :-2], a, mass), -1)


def read(z, logits, *, fixed=False):
    """B,H,T,D moments and B,T,H gate logits -> B,T,H,D."""
    g = logits.transpose(1, 2).unsqueeze(-1).sigmoid()
    t = torch.arange(1, z.size(2)+1, device=z.device, dtype=z.dtype)[None, None, :, None]
    a, mass = (.5, .25) if fixed else z[..., -2:].split(1, dim=-1)
    scale = 3*g/(1/t+a+(1+g)*mass)
    return F.pad(z[..., :-2]*scale, (0, 2)).transpose(1, 2).contiguous()


def prior_read(z, logits):
    """Renormalize only by the attention-weighted source mass."""
    g = logits.transpose(1, 2).unsqueeze(-1).sigmoid()
    return F.pad(z[..., :-2]*(g/(z[..., -1:]+1e-8)), (0, 2)).transpose(1, 2)


class TransportAttention(nn.Module):
    """Reuse the control's projections, optimizer references and full RoPE."""
    def __init__(self, src, mode, *, fused=False):
        super().__init__()
        if mode not in ('base', 'gate', 'transport', 'fixed', 'prior', 'linear', 'linear_prior'):
            raise ValueError(mode)
        self.mode, self.fused = mode, fused
        self.n_heads, self.head_dim = src.n_heads, src.head_dim
        self.qkv, self.proj = src.qkv, src.proj
        if mode != 'base':
            self.gate_proj = src.gate_proj
        for name in ('rope_cos', 'rope_sin'):
            self.register_buffer(name, getattr(src, name), persistent=False)

    def forward(self, x):
        b, t, width = x.shape
        heads = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
        if self.fused:
            from lab.flash_kpa_rope import project_heads
            from lab.flash_transport import transform, finish
            q, k, v = project_heads(heads, self.rope_cos, self.rope_sin)
        else:
            q, k, v = heads.transpose(1, 3).unbind(2)
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)
        if self.mode in ('linear', 'linear_prior'):
            from lab.kpa_linear import linear_fla, recurrent
            backend = linear_fla if self.fused else recurrent
            y, _ = backend(q, k, v, self.gate_proj(x), prior=self.mode == 'linear_prior')
            return self.proj(y.to(v.dtype).reshape(b, t, width))
        if self.mode in ('transport', 'fixed', 'prior'):
            v = transform(v) if self.fused else pack(v)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.mode == 'base':
            y = z.transpose(1, 2).contiguous()
        else:
            logits = self.gate_proj(x)
            if self.fused:
                y = finish(z, logits, self.mode)
            elif self.mode == 'gate':
                y = z.transpose(1, 2)*logits.sigmoid().unsqueeze(-1)
            elif self.mode == 'prior':
                y = prior_read(z, logits)
            else:
                y = read(z, logits, fixed=self.mode == 'fixed')
        return self.proj(y.reshape(b, t, width))
