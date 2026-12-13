"""Linear-work KPA output gains. The SDPA read still attends over the full prefix."""
import math

import torch
from torch.nn import functional as F

from lab.kpa_controls import ControlledAttention, flux_terms, mean_gain
from lab.model import apply_rope, precompute_rope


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
    gain_transform = None  # Optional intervention for the unfused NORM evaluation.

    def __init__(self, cfg, mode, *, full_rope=False):
        super().__init__(cfg, "dot_mean")
        if mode not in ("self", "norm", "mean"):
            raise ValueError(mode)
        self.gain_mode = mode
        self.full_rope = full_rope
        if full_rope:
            self.cos, self.sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len)

    def forward(self, x):
        if self.window is not None:
            raise ValueError("Window interventions are not supported")
        if self.gain_transform is not None and (self.training or self.use_fused_gain or self.gain_mode != "norm"):
            raise ValueError("Gain interventions require unfused NORM evaluation")
        b, t, width = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, -1).transpose(1, 3).unbind(2)
        d = q.shape[-1] // 4
        def rotate(z):
            if self.full_rope:
                return apply_rope(z, self.cos, self.sin)
            return torch.cat((apply_rope(z[..., :d], self.cos, self.sin), z[..., d:]), -1)
        q, k = rotate(q), rotate(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.gain_mode == "tangent":
            if self.use_fused_gain:
                from lab.flash_tangent import fused_tangent
                y = fused_tangent(q, y, self.g0, self.g1, self.slope[:, :, :t],
                                  self.offset[:, :, :t], self.center)
            else:
                gain = self.gain(q.float().unflatten(-1, (4, d)))
                y = (y * gain).to(y.dtype)
        elif self.use_fused_gain:
            g0, g1 = F.softplus(self.g0) + 1e-3, F.softplus(self.g1)
            from lab.flash_local import fused_gain
            y = fused_gain(q, k, y, g0, g1, self.gain_mode)
        else:
            g0, g1 = F.softplus(self.g0) + 1e-3, F.softplus(self.g1)
            dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            split_q = q.to(dtype).unflatten(-1, (4, d))
            gain = local_gain(split_q, k.to(dtype).unflatten(-1, (4, d)),
                              self.count[:, :, :t], g0, g1, self.gain_mode)
            if self.gain_transform is not None:
                gain = self.gain_transform(gain, split_q)
            y = (y * gain).to(y.dtype)
        return self.proj(y.transpose(1, 2).reshape(b, t, width))


def norm_response(energy, count, g0, g1):
    """Evaluate the NORM gate and d log(gate) / d energy in closed form."""
    bind = math.log(2.)
    on = bind + 1.e-4
    d1, d2, d3 = (on + g0 + g1 * energy).unbind(-1)
    prior = d1*d2*d3 / (count.squeeze(-1)*bind*on**3)
    a = d2*d3 / (d1*on**2)
    b = d3 / (d2*on)
    c = 1. / d3
    gain = (prior+a+b+c).reciprocal().unsqueeze(-1)
    grad = torch.stack(((a-prior)/d1, (b-prior-a)/d2, (c-prior-a-b)/d3), -1)
    return gain, gain * g1 * grad


class TangentAttention(LocalGainAttention):
    """Affine sigmoid on the same query statistics with matched initial sensitivity."""
    def __init__(self, cfg, *, full_rope=False):
        super().__init__(cfg, "norm", full_rope=full_rope)
        self.gain_mode = "tangent"
        self.center = cfg.d_model * .02**2
        with torch.no_grad():
            gain, score = norm_response(self.center, self.count.double(),
                                        F.softplus(self.g0.double())+.001, F.softplus(self.g1.double()))
            self.register_buffer("offset", torch.logit(gain[:, :1]).float(), persistent=False)
            self.register_buffer("slope", (score/(1-gain))[:, :1].float(), persistent=False)
        # The paired initialization digest excludes the gain parameters g0 and g1.
        self.g0 = torch.nn.Parameter(torch.zeros_like(self.g0))  # slope corrections
        self.g1 = torch.nn.Parameter(torch.zeros(1, self.heads, 1, 1))  # intercept correction

    def gain(self, q):
        t = q.shape[2]
        delta = q[..., 1:, :].square().mean(-1) - self.center
        score = ((self.slope[:, :, :t] + self.g0) * delta).sum(-1, keepdim=True)
        return (self.offset[:, :, :t] + self.g1 + score).sigmoid()
