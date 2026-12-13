"""Inference-only, fixed-batch FP32 KV cache for the original KPA and SDPA layers."""
import math

import torch
from torch.nn import functional as F

from lab.model import StandardCausalAttention, apply_rope
from lab.plugins.v3_iso_ablations import IsoKineticProofreadingAttention


class AttentionCache:
    """Use a fresh cache per layer and stream. Keep weights and batch order fixed."""

    @torch.no_grad()
    def __init__(self, layer, batch_size, capacity):
        self.kpa = isinstance(layer, IsoKineticProofreadingAttention)
        if self.kpa:
            if not (layer.use_dist_off and layer.use_abstention and layer.n_stages == 3):
                raise ValueError("Only full M=3 KPA is supported")
        elif not isinstance(layer, StandardCausalAttention):
            raise TypeError("Expected standard attention or KPA")
        if layer.training or next(layer.parameters()).dtype != torch.float32:
            raise ValueError("Use an eval-mode FP32 layer")
        if not (0 < capacity <= len(layer.rope_cos)) or batch_size <= 0:
            raise ValueError("Invalid batch size or capacity")
        self.layer = layer
        self.length = 0
        b, h, d = batch_size, layer.n_heads, layer.head_dim
        self.v = layer.rope_cos.new_empty(b, h, capacity, d)
        if self.kpa:
            self.k = self.v.new_empty(b, h, 4, capacity, d // 4)
            self.k2 = self.v.new_empty(b, h, 3, capacity)
            self.g0 = F.softplus(layer.gamma0_raw.squeeze(-1)) + 1e-3
            self.g1 = F.softplus(layer.gamma1_raw.squeeze(-1))
        else:
            self.k = torch.empty_like(self.v)
            self.k2 = None

    @property
    def cache_bytes(self):
        return sum(z.numel() * z.element_size() for z in (self.k, self.v, self.k2) if z is not None)

    def _append(self, x):
        layer = self.layer
        b, h, limit, d = self.v.shape
        if (layer.training or x.dtype != self.v.dtype or x.device != self.v.device
                or x.ndim != 3 or x.size(0) != b or x.size(-1) != h*d):
            raise ValueError("Expected [batch, time, width] on the eval layer's FP32 device")
        start, t = self.length, x.size(1)
        end = start + t
        if not t or end > limit:
            raise ValueError("Empty input or cache capacity exceeded")
        c, s = layer.rope_cos[start:end], layer.rope_sin[start:end]
        if self.kpa:
            def project(proj):
                z = proj(x).view(b, t, h, 4, d // 4).permute(0, 2, 3, 1, 4)
                z[:, :, 0] = apply_rope(z[:, :, 0], c, s)
                return z
            q, k = project(layer.q_proj), project(layer.k_proj)
            v = layer.v_proj(x).view(b, t, h, d).transpose(1, 2)
            self.k2[..., start:end] = k[:, :, 1:].square().sum(-1)
        else:
            q, k, v = layer.qkv(x).view(b, t, 3, h, d).transpose(1, 3).unbind(2)
            q, k = apply_rope(q, c, s), apply_rope(k, c, s)
        self.k[..., start:end, :] = k
        self.v[:, :, start:end] = v
        self.length = end
        return q

    @torch.no_grad()
    def prefill(self, x):
        """Cache an already available layer input, without returning prefix outputs."""
        self._append(x)

    @torch.no_grad()
    def step(self, x):
        """Append one token and return its attention output, including W_O."""
        if x.ndim != 3 or x.size(1) != 1:
            raise ValueError("step requires exactly one token")
        q = self._append(x)
        k, v = self.k[..., :self.length, :], self.v[:, :, :self.length]
        if not self.kpa:
            # Every cached key, including the current one, is visible.
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            return self.layer.proj(y.reshape(x.shape))

        d = q.size(-1)
        dot = (q @ k.transpose(-1, -2)).squeeze(-2)
        rates = F.softplus(dot / math.sqrt(d))
        on = rates[:, :, 1:] + 1e-4
        dist = (q[:, :, 1:].square().sum(-1) + self.k2[..., :self.length]
                - 2 * dot[:, :, 1:]).clamp_min_(0) / d
        denom = on + (self.g0 + self.g1 * dist)
        a, b, c = (on / denom).unbind(2)
        ab = a * b
        abc = ab * c
        d1, d2, d3 = denom.unbind(2)
        load = a / d1 + ab / d2 + abc / d3
        bind = rates[:, :, 0]
        phi = (bind * abc) / (1 + (bind * load).sum(-1, keepdim=True))
        return self.layer.out_proj((phi.unsqueeze(-2) @ v).reshape(x.shape))
