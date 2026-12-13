"""Factorial controls for KPA. All variants share the same Q/K/V/O layout."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from lab.model import apply_rope, precompute_rope

# "dot" rotates only the binding slice. "full" uses ordinary full-head RoPE.
MODES = ("full", "dot", "gate", "dot_fixed", "dot_mean", "dot_mass",
         "proof", "proof_fixed", "kpa", "dot_recent16")


def flux_terms(dot, dist, g0, g1):
    """Scaled inner products (...,4), mean squared distances (...,3)."""
    bind = F.softplus(dot[..., :1])
    on = F.softplus(dot[..., 1:]) + 1e-4
    total = on + g0 + g1 * dist
    survival = (on / total).cumprod(-1)
    return bind * survival[..., -1:], bind * (survival / total).sum(-1, keepdim=True)


def mean_gain(q, k, count, g0, g1):
    """Evaluate the kinetics once per prefix at the mean sufficient statistics."""
    d = q.shape[-1]
    mean_k = k.cumsum(2) / count.unsqueeze(-1)
    cross = (q * mean_k).sum(-1)
    q2 = q[..., 1:, :].square().mean(-1)
    k2 = k[..., 1:, :].square().mean(-1).cumsum(2) / count
    dist = (q2 + k2 - (2 / d) * cross[..., 1:]).clamp_min(0)
    u, load = flux_terms(cross / math.sqrt(d), dist, g0, g1)
    return u / (count.reciprocal() + load)


def recent_gain(q, k, count, g0, g1, window=16):
    """Estimate mean flux/load over the prefix with the last W keys, including self."""
    d, t = q.size(-1), q.size(2)
    w = min(t, window)
    # Unfold produces a strided view. No full query-key matrix for the gate.
    def windows(z):
        padded = F.pad(z, (0, 0, 0, 0, w - 1, 0))
        return padded.unfold(2, w, 1).movedim(-1, 3)

    cross = (q.unsqueeze(3) * windows(k)).sum(-1)
    q2 = q[..., 1:, :].square().mean(-1).unsqueeze(3)
    k2 = windows(k[..., 1:, :].square().mean(-1, keepdim=True)).squeeze(-1)
    dist = (q2 + k2 - (2 / d) * cross[..., 1:]).clamp_min(0)
    u, load = flux_terms(cross / math.sqrt(d), dist, g0.unsqueeze(2), g1.unsqueeze(2))
    valid = count > torch.arange(w - 1, -1, -1, device=q.device)
    def local_sum(values):
        return (values.squeeze(-1) * valid).sum(-1, keepdim=True)
    return local_sum(u) / (count.clamp_max(w) / count + local_sum(load))


def pair_terms(q, k, g0, g1):
    d = q.shape[-1]
    dot = (q.transpose(2, 3) @ k.transpose(2, 3).transpose(-1, -2)).movedim(2, -1)
    q2 = q[..., 1:, :].square().mean(-1).unsqueeze(3)
    k2 = k[..., 1:, :].square().mean(-1).unsqueeze(2)
    dist = (q2 + k2 - (2 / d) * dot[..., 1:]).clamp_min(0)
    u, load = flux_terms(dot / math.sqrt(d), dist, g0.unsqueeze(2), g1.unsqueeze(2))
    return u.squeeze(-1).tril(), load.squeeze(-1).tril()


class ControlledAttention(nn.Module):
    def __init__(self, cfg, mode):
        super().__init__()
        width, heads = cfg.d_model, cfg.n_heads
        if mode not in MODES or width % (8 * heads):
            raise ValueError((mode, width, heads))
        self.mode, self.heads = mode, heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        size = width // heads
        c, s = precompute_rope(size if mode == "full" else size // 4, cfg.max_seq_len)
        self.register_buffer("cos", c, persistent=False)
        self.register_buffer("sin", s, persistent=False)
        count = torch.arange(1, cfg.max_seq_len + 1, dtype=torch.float32)[None, None, :, None]
        self.register_buffer("count", count, persistent=False)
        if mode == "gate":
            # Do not advance the shared model's initialization RNG.
            self.gate_w = nn.Parameter(torch.zeros(heads, width))
            self.gate_b = nn.Parameter(torch.zeros(heads))
        elif mode not in ("dot", "full"):
            g0 = torch.full((1, heads, 1, 3), -1.)
            g1 = torch.zeros_like(g0)
            if mode != "dot_fixed":
                self.g0 = nn.Parameter(g0)
                self.g1 = nn.Parameter(g1)
            if mode.endswith("_fixed"):
                u, load = flux_terms(torch.zeros(4), torch.zeros(3),
                                     F.softplus(g0) + 1e-3, F.softplus(g1))
                self.register_buffer("fixed", u / (count.reciprocal() + load), persistent=False)

    flash_variant = None
    flash_tiles = (64, 64, 64, 32)
    flash_launch = (4, 2, 4, 2)
    flash_dot_prec = "tf32"
    flash_read = "plain"
    flash_direct = False
    flash_layout = None
    flash_joint = False
    window = None  # Optional evaluation intervention, including the current token.

    def forward(self, x):
        b, t, width = x.shape
        packed = self.qkv(x).view(b, t, 3, self.heads, -1)
        r = self.cos.size(-1) * 2

        def rotate(z):
            first = apply_rope(z[..., :r], self.cos, self.sin)
            return first if r == z.size(-1) else torch.cat((first, z[..., r:]), -1)

        if self.flash_layout is not None:
            if self.flash_layout not in ("native", "fp32") or not self.flash_direct:
                raise ValueError("Fused layout requires direct head input")
            from lab.flash_kpa_rope import project_heads
            q, k, v = project_heads(packed, self.cos, self.sin, fp32=self.flash_layout == "fp32")
        else:
            q, k, v = packed.transpose(1, 3).unbind(2)
            q, k = rotate(q), rotate(k)
        if self.flash_joint and not self.flash_direct:
            raise ValueError("Joint backward in this module requires direct head input")
        mode = self.mode
        if self.flash_read != "plain" and (mode != "kpa" or self.flash_variant is None or self.training):
            raise ValueError("Diagnostic reads require Flash-KPA in eval mode")
        if self.flash_direct and (mode != "kpa" or self.flash_variant is None):
            raise ValueError("Direct head input requires Flash-KPA")
        mask = None
        if self.window is not None:
            if self.window < 1 or mode not in ("full", "kpa", "proof_fixed"):
                raise ValueError("Window intervention only supports full, kpa and proof_fixed")
            mask = torch.ones(t, t, device=x.device, dtype=torch.bool).tril().triu(1-self.window)
        if mode not in ("proof", "proof_fixed", "kpa"):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        if mode == "gate":
            y = y * F.linear(x, self.gate_w, self.gate_b).sigmoid().transpose(1, 2).unsqueeze(-1)
        if hasattr(self, "g0"):
            q = q.unflatten(-1, (4, -1))
            k = k.unflatten(-1, (4, -1))
            g0, g1 = F.softplus(self.g0) + 1e-3, F.softplus(self.g1)
            if self.flash_variant is not None:
                from lab.flash_kpa import flash_kpa_triton
                if (mode not in ("proof_fixed", "proof", "kpa", "dot_mass") or mask is not None
                        or (mode in ("proof", "proof_fixed")) != (self.flash_variant == "fixed")):
                    raise ValueError("Incompatible Flash-KPA variant or window")
                if self.flash_direct:
                    from lab.flash_kpa import flash_kpa_heads
                    read = flash_kpa_heads(
                        q.flatten(-2), k.flatten(-2), v,
                        g0.reshape(1, self.heads, 3, 1, 1), g1.reshape(1, self.heads, 3, 1, 1),
                        self.flash_dot_prec, variant=self.flash_variant, tiles=self.flash_tiles,
                        launch=self.flash_launch, read=self.flash_read, joint=self.flash_joint)
                else:
                    qs, ks = q.transpose(2, 3).float(), k.transpose(2, 3).float()
                    # With all-one values the dynamic kernel returns exactly the
                    # row mass. Its gradient flows through the rates, Q and K.
                    values = torch.ones_like(v, dtype=torch.float32) if mode == "dot_mass" else v.float()
                    read = flash_kpa_triton(
                        qs[:, :, 0], ks[:, :, 0], qs[:, :, 1:], ks[:, :, 1:], values,
                        g0.reshape(1, self.heads, 3, 1, 1), g1.reshape(1, self.heads, 3, 1, 1),
                        self.flash_dot_prec, variant=self.flash_variant, tiles=self.flash_tiles,
                        launch=self.flash_launch, read=self.flash_read)
                y = y * read[..., :1] if mode == "dot_mass" else read
            elif mode == "dot_recent16":
                y = y * recent_gain(q, k, self.count[:, :, :t], g0, g1)
            elif mode == "dot_mean":
                y = y * mean_gain(q, k, self.count[:, :, :t], g0, g1)
            else:
                u, load = pair_terms(q, k, g0, g1)
                if mask is not None:
                    u, load = u * mask, load * mask
                denom = 1 + load.sum(-1, keepdim=True)
                if mode == "dot_mass":
                    y = y * (u.sum(-1, keepdim=True) / denom)
                elif mode == "kpa":
                    y = (u / denom) @ v
                else:
                    y = (u / u.sum(-1, keepdim=True).clamp_min(1e-30)) @ v
        if mode.endswith("_fixed"):
            gain = self.fixed[:, :, :t]
            if self.window is not None:
                gain = gain.index_select(2, torch.arange(t, device=x.device).clamp_max(self.window-1))
            y = y * gain
        return self.proj(y.transpose(1, 2).reshape(b, t, width))
