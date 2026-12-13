"""Full-width rotary local SDPA plus an optional content-only distant read."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from lab.kpa_controls import ControlledAttention, pair_terms
from lab.model import apply_rope


class FarAttention(ControlledAttention):
    """Last two layers may add a separate branch for keys at distance >= span."""
    intervention = "native"

    def __init__(self, cfg, mode, span=64):
        if mode not in ("global", "near", "dot", "mass", "proof") or span < 1:
            raise ValueError((mode, span))
        super().__init__(cfg, "full")
        self.route = mode
        self.span = span
        self.gate_w = nn.Parameter(torch.zeros(self.heads, cfg.d_model))
        self.gate_b = nn.Parameter(torch.zeros(self.heads))
        if mode in ("mass", "proof"):
            self.g0 = nn.Parameter(torch.full((1, self.heads, 1, 3), -1.))
            self.g1 = nn.Parameter(torch.zeros_like(self.g0))
        elif mode == "dot":
            self.g0 = nn.Parameter(torch.full((1, self.heads, 1, 1), -math.log(3.)))

    def kinetic(self, q, k, v):
        """Aligned causal read. Ones in V give the exact kinetic row mass."""
        q, k = (x.float().unflatten(-1, (4, -1)) for x in (q, k))
        a, c = F.softplus(self.g0)+.001, F.softplus(self.g1)
        if self.flash_variant is not None:
            from lab.flash_kpa import flash_kpa_triton
            if self.flash_variant not in ("legacy", "packed", "reuse", "key_major", "reduce", "key_reduce"):
                raise ValueError(self.flash_variant)
            q, k = q.transpose(2, 3), k.transpose(2, 3)
            return flash_kpa_triton(
                q[:, :, 0], k[:, :, 0], q[:, :, 1:], k[:, :, 1:], v.float(),
                a.reshape(1, self.heads, 3, 1, 1), c.reshape(1, self.heads, 3, 1, 1),
                self.flash_dot_prec, variant=self.flash_variant, tiles=self.flash_tiles,
                launch=self.flash_launch)
        with torch.autocast(q.device.type, enabled=False):
            u, load = pair_terms(q, k, a, c)
            return (u / (1+load.sum(-1, keepdim=True))) @ v.float()

    def distant(self, q, k, v):
        # Query i+span and key j in the original sequence now meet iff j <= i.
        q, k, v = q[:, :, self.span:], k[:, :, :-self.span], v[:, :, :-self.span]
        uniform = self.intervention == "uniform"
        if self.route == "proof" and not uniform:
            return self.kinetic(q, k, v)
        if self.route == "dot":
            gain = self.g0.sigmoid()
        else:
            gain = self.kinetic(q, k, torch.ones_like(v))[..., :1]
        if uniform:
            y = v.float().cumsum(2) / self.count[:, :, :v.size(2)]
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return gain * y

    def forward(self, x):
        if self.intervention not in ("native", "off", "uniform") or (
                self.training and self.intervention != "native"):
            raise ValueError("Interventions are for evaluation only")
        b, t, width = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, -1).transpose(1, 3).unbind(2)
        qr, kr = (apply_rope(z, self.cos, self.sin) for z in (q, k))
        mask = None
        if self.route != "global" and t > self.span:
            mask = torch.ones(t, t, device=x.device, dtype=torch.bool).tril().triu(1-self.span)
        y = F.scaled_dot_product_attention(qr, kr, v, attn_mask=mask, is_causal=mask is None)
        if t > self.span and self.route in ("mass", "proof", "dot") and self.intervention != "off":
            far = self.distant(q, k, v)
            tail = y[:, :, self.span:] + far.to(y.dtype)
            y = torch.cat((y[:, :, :self.span], tail), dim=2)
        gate = F.linear(x, self.gate_w, self.gate_b).sigmoid().transpose(1, 2).unsqueeze(-1)
        y = y * gate.to(y.dtype)
        return self.proj(y.transpose(1, 2).reshape(b, t, width))
