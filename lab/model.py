import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    vocab_size: int = 512
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 768
    max_seq_len: int = 256
    dropout: float = 0.0
    idea_id: str = "BASELINE"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


def precompute_rope(dim: int, max_seq_len: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:T].to(device=x.device, dtype=x.dtype)[None, None, :, :]
    s = sin[:T].to(device=x.device, dtype=x.dtype)[None, None, :, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack([out1, out2], dim=-1).flatten(-2)


class StandardCausalAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        cos, sin = precompute_rope(self.head_dim, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), self.rope_cos, self.rope_sin)
        k = apply_rope(k.transpose(1, 2), self.rope_cos, self.rope_sin)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))


class StandardSwiGLUFFN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w12 = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        attn_module: Optional[nn.Module] = None,
        ffn_module: Optional[nn.Module] = None,
        res_module: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = attn_module if attn_module is not None else StandardCausalAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = ffn_module if ffn_module is not None else StandardSwiGLUFFN(cfg)
        self.res_module = res_module
        self.norm_res = RMSNorm(cfg.d_model) if res_module is not None else None

    def forward(self, x: torch.Tensor, prev_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = x + self.attn(self.norm1(x))
        h = h + self.ffn(self.norm2(h))
        if self.res_module is not None:
            h = self.res_module(h, prev_x=prev_x)
        return h


class NovelLabLM(nn.Module):
    def __init__(self, cfg: ModelConfig, plugin_spec=None):
        super().__init__()
        self.cfg = cfg
        self.plugin_spec = plugin_spec
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.tok_rep = None
        self.inf_dyn = None

        comp = plugin_spec.component if plugin_spec is not None else "BASELINE"
        slot = plugin_spec.slot if plugin_spec is not None else comp
        builder = plugin_spec.builder if plugin_spec is not None else None

        if slot == "Tokenizer_Representation" and builder is not None:
            self.tok_rep = builder(cfg)

        blocks = []
        for layer_idx in range(cfg.n_layers):
            if slot == "Block" and builder is not None:
                blocks.append(builder(cfg, layer_idx=layer_idx))
            else:
                attn_m = builder(cfg, layer_idx=layer_idx) if slot in ("Attention", "Memory_KV") else None
                ffn_m = builder(cfg, layer_idx=layer_idx) if slot == "FFN" else None
                res_m = builder(cfg, layer_idx=layer_idx) if slot == "Residual_Topology" else None
                blocks.append(TransformerBlock(cfg, attn_module=attn_m, ffn_module=ffn_m, res_module=res_m))
        self.blocks = nn.ModuleList(blocks)

        if slot == "Inference_Dynamics" and builder is not None:
            self.inf_dyn = builder(cfg)

        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        if self.tok_rep is not None:
            x = self.tok_rep(x)
        prev_x = torch.zeros_like(x)
        for blk in self.blocks:
            nxt = blk(x, prev_x=prev_x)
            prev_x = x
            x = nxt
        if self.inf_dyn is not None:
            x = self.inf_dyn(x)
        x = self.norm_f(x)
        return self.lm_head(x)


def build_model_and_optimizer(cfg: ModelConfig, lr: float = 3e-4, weight_decay: float = 0.01):
    from lab.registry import load_all_plugins, REGISTRY
    load_all_plugins()
    spec = None if cfg.idea_id == "BASELINE" else REGISTRY[cfg.idea_id]
    model = NovelLabLM(cfg, plugin_spec=spec)
    if spec is not None and spec.slot == "Learning_Rule":
        opt = spec.builder(model, lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    return model, opt
