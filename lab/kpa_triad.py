"""Local controls for a 6 local / 3 recurrent / 3 global attention model."""
import torch
from torch import nn
from torch.nn import functional as F

from lab.kpa_transport import TransportAttention
from lab.model import apply_rope, precompute_rope

WIDTH = 64
LAYERS = dict(base=("base",)*4, gate=("gate",)*4, hybrid=("linear",)*3+("gate",),
              local=("local", "local", "linear", "gate"),
              gated=("gated", "gated", "linear", "gate"),
              kinetic=("kinetic", "kinetic", "linear", "gate"))


def local_sdpa(q, k, v):
    """Adjacent-block causal Softmax. The two causal windows overlap by one block.

    Pair even and odd blocks, then odd and even. Only the trailing block of each
    pair is used, except at the start of the sequence. No quadratic global mask.
    """
    b, h, t, d = q.shape
    if t == 0 or t % (2*WIDTH):
        raise ValueError("expected a positive multiple of 128 tokens")

    def pairs(*xs):
        q1, k1, v1 = [x.reshape(-1, 1, 2*WIDTH, d) for x in xs]
        return F.scaled_dot_product_attention(q1, k1, v1, is_causal=True).reshape(b, h, -1, WIDTH, d)

    main = pairs(q, k, v)
    if t == 2*WIDTH:
        return main.flatten(2, 3)
    other = pairs(*(z[:, :, WIDTH:-WIDTH] for z in (q, k, v)))
    evens = torch.cat((main[:, :, :1], other[:, :, 1::2]), dim=2)
    return torch.stack((evens, main[:, :, 1::2]), 3).reshape(b, h, t, d)


class Adjacent(nn.Module):
    """Keep full-width RoPE, shared projections and the same causal mask."""
    def __init__(self, src, kind, *, fused=True):
        super().__init__()
        if kind not in ("local", "gated", "kinetic") or src.head_dim != 64:
            raise ValueError(kind)
        self.kind, self.fused, self.heads = kind, fused, src.n_heads
        self.qkv, self.proj = src.qkv, src.proj
        self.register_buffer("cos", src.rope_cos, persistent=False)
        self.register_buffer("sin", src.rope_sin, persistent=False)
        if kind == "gated":
            self.gate_proj = src.gate_proj
        elif kind == "kinetic":
            p = self.qkv.weight
            self.g0 = nn.Parameter(p.new_full((1, self.heads, 3, 1, 1), -1.))
            self.g1 = nn.Parameter(torch.zeros_like(self.g0))
        self.intervention = None
        self.direct_softmax = False
        self.train_mass = False

    def forward(self, x):
        b, t, d = x.shape
        raw = self.qkv(x).view(b, t, 3, self.heads, 64)
        if self.fused:
            from lab.flash_kpa_rope import project_heads
            q, k, v = project_heads(raw, self.cos, self.sin)
        else:
            q, k, v = raw.transpose(1, 3).unbind(2)
            q, k = (apply_rope(a, self.cos, self.sin) for a in (q, k))
        if self.kind == "kinetic":
            g0, g1 = F.softplus(self.g0)+.001, F.softplus(self.g1)
            if self.intervention not in (None, "mass") or (self.training and self.intervention):
                raise ValueError("mass intervention is evaluation-only")
            mass = self.train_mass or self.intervention == "mass"
            values = torch.ones_like(v) if mass else v
            if self.fused:
                from lab.flash_kpa import flash_kpa_heads
                y = flash_kpa_heads(q, k, values, g0, g1, joint=True, read="adjacent", span=WIDTH,
                                    tiles=(32, 32, 32, 16), launch=(4, 1, 2, 1))
            else:
                from lab.kpa_blocks import block_read
                y = block_read(q.unflatten(-1, (4, 16)), k.unflatten(-1, (4, 16)), values,
                               g0.flatten(2).unsqueeze(2), g1.flatten(2).unsqueeze(2),
                               width=WIDTH, keep=1, route="recent", compress=False)
            if mass:
                if self.direct_softmax:
                    from lab.flash_adjacent import adjacent_softmax
                    y = y[..., :1]*adjacent_softmax(q, k, v)
                else:
                    y = y[..., :1]*local_sdpa(q, k, v)
        elif self.direct_softmax:
            from lab.flash_adjacent import adjacent_softmax
            y = adjacent_softmax(q, k, v)
        else:
            y = local_sdpa(q, k, v)
        if self.kind == "gated":
            logits = self.gate_proj(x)
            if self.fused:
                from lab.flash_transport import finish
                out = finish(y, logits, "gate")
            else:
                out = y.transpose(1, 2)*logits.sigmoid().unsqueeze(-1)
        else:
            out = y.to(v.dtype).transpose(1, 2)
        return self.proj(out.reshape(b, t, d))


def install(model, mode, length, *, fused=True):
    """Replace attention before creating AdamW, since local modules change parameter sets."""
    if len(model.blocks) % 4 or length % (2*WIDTH):
        raise ValueError("incomplete layer or token blocks")
    for i, block in enumerate(model.blocks):
        src = block.attn
        c, s = precompute_rope(src.head_dim, length)
        src.rope_cos, src.rope_sin = c.to(src.rope_cos), s.to(src.rope_sin)
        kind = LAYERS[mode][i % 4]
        cls = Adjacent if kind in ("local", "gated", "kinetic") else TransportAttention
        block.attn = cls(src, kind, fused=fused)
    return model
