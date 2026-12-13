"""Linear-work KPA output gains. The SDPA read still attends over the full prefix."""
import math

import torch
from torch.nn import functional as F

from lab.kpa_controls import ControlledAttention, flux_terms, mean_gain
from lab.model import apply_rope


def local_gain(q, k, count, g0, g1, mode):
    """Inputs [B,H,T,4,D]. The neutral key is zero, not a learned embedding."""
    if mode == "mean":
        return mean_gain(q, k, count, g0, g1)
    if mode == "self":
        dot = (q*k).sum(-1) / math.sqrt(q.shape[-1])
        dist = (q[..., 1:, :] - k[..., 1:, :]).square().mean(-1)
    elif mode == "norm":
        dot = q.new_zeros(4)
        dist = q[..., 1:, :].square().mean(-1)
    else:
        raise ValueError(mode)
    u, load = flux_terms(dot, dist, g0, g1)
    return u / (count.reciprocal() + load)


class LocalGainAttention(ControlledAttention):
    """Full causal SDPA with one kinetic evaluation per token and head."""
    use_fused_gain = False

    def __init__(self, cfg, mode):
        super().__init__(cfg, "dot_mean")
        if mode not in ("self", "norm", "mean"):
            raise ValueError(mode)
        self.gain_mode = mode

    def forward(self, x):
        if self.window is not None:
            raise ValueError("Window interventions are not supported")
        b, t, width = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, -1).transpose(1, 3).unbind(2)
        d = q.shape[-1] // 4
        def rotate(z):
            return torch.cat((apply_rope(z[..., :d], self.cos, self.sin), z[..., d:]), -1)
        q, k = rotate(q), rotate(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        g0, g1 = F.softplus(self.g0) + 1e-3, F.softplus(self.g1)
        if self.use_fused_gain:
            from lab.flash_local import fused_gain
            y = fused_gain(q, k, y, g0, g1, self.gain_mode)
        else:
            dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            gain = local_gain(q.to(dtype).unflatten(-1, (4, d)), k.to(dtype).unflatten(-1, (4, d)),
                              self.count[:, :, :t], g0, g1, self.gain_mode)
            y = (y * gain).to(y.dtype)
        return self.proj(y.transpose(1, 2).reshape(b, t, width))
