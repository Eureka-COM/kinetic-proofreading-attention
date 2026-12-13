"""Batch 2 Suite V3 matched-projection variants and causal ablations:
  - IDEA-104-ISO    : Kinetic Proofreading Attention with d_s = head_dim // 4 (matched W_Q/W_K/W_V/W_O projections + 2*H*M scalar rates)
  - ABL-104-SINGLE  : Single-stage M=1 rational retrieval (matched projection params)
  - ABL-104-GATE    : Standard Softmax + Query-Controlled Headwise SDPA Output Gate
  - ABL-104-ELMGATE : Standard Softmax + Query-Controlled Elementwise G1 SDPA Output Gate (Qiu et al., NeurIPS 2025 / Qwen3-Next)
  - ABL-020-GQA     : Pure GQA without Einselection (matched param & KV to IDEA-020)
  - ABL-020-LINEAR  : GQA + learnable cross-head linear mixing (Knocking/Talking-Heads control)
  - IDEA-130-ISO    : Stackelberg Bilevel Block with low-rank leader gain W_L (r=16, <0.3% param overhead)
  - ABL-130-ORTHO   : Sherman-Morrison FFN orthogonalization ONLY (no leader lookahead probe)
"""
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional

from lab.model import (
    ModelConfig,
    RMSNorm,
    StandardCausalAttention,
    StandardSwiGLUFFN,
    precompute_rope,
    apply_rope,
)
from lab.registry import register_idea


def _proofread_core_eager(
    q0: torch.Tensor,
    k0: torch.Tensor,
    qm: torch.Tensor,
    km: torch.Tensor,
    v: torch.Tensor,
    gamma0_raw: torch.Tensor,
    gamma1_raw: Optional[torch.Tensor],
    causal_mask: torch.Tensor,
    n_stages: int,
    d_s: int,
    use_dist_off: bool,
    use_abstention: bool,
) -> torch.Tensor:
    inv_sqrt_ds = 1.0 / math.sqrt(d_s)
    inv_ds = 1.0 / float(d_s)
    k0_rate = F.softplus(torch.matmul(q0, k0.transpose(-2, -1)) * inv_sqrt_ds) * causal_mask

    gamma0 = F.softplus(gamma0_raw.float()) + 1e-3
    gamma1 = F.softplus(gamma1_raw.float()) if (use_dist_off and gamma1_raw is not None) else None

    cum_eta = None
    L_load = None
    for m in range(n_stages):
        qm_m = qm[:, :, m]
        km_m = km[:, :, m]
        dot_m = torch.matmul(qm_m, km_m.transpose(-2, -1))
        k_plus_m = F.softplus(dot_m * inv_sqrt_ds) + 1e-4
        if gamma1 is not None:
            q_sq_m = (qm_m * qm_m).sum(dim=-1, keepdim=True)
            k_sq_m = (km_m * km_m).sum(dim=-1).unsqueeze(-2)
            dist_sq_m = (q_sq_m + k_sq_m - 2.0 * dot_m).clamp_min(0.0) * inv_ds
            k_off_m = gamma0[:, :, m] + gamma1[:, :, m] * dist_sq_m
        else:
            k_off_m = gamma0[:, :, m]
        denom_m = k_plus_m + k_off_m
        eta_m = k_plus_m / denom_m
        cum_eta = eta_m if cum_eta is None else (cum_eta * eta_m)
        if use_abstention:
            term_m = cum_eta / denom_m
            L_load = term_m if L_load is None else (L_load + term_m)

    if use_abstention:
        L_load = L_load * causal_mask
        E_free = 1.0 / (1.0 + (k0_rate * L_load).sum(dim=-1, keepdim=True))
        phi = E_free * k0_rate * cum_eta * causal_mask
    else:
        raw_w = k0_rate * cum_eta * causal_mask
        phi = raw_w / (raw_w.sum(dim=-1, keepdim=True) + 1e-6)
    return torch.matmul(phi, v)


_COMPILED_PROOFREAD_CORE = None
_COMPILE_DISABLED = False


def _get_compiled_proofread_core():
    global _COMPILED_PROOFREAD_CORE, _COMPILE_DISABLED
    if _COMPILE_DISABLED:
        return _proofread_core_eager
    if _COMPILED_PROOFREAD_CORE is None:
        try:
            _COMPILED_PROOFREAD_CORE = torch.compile(_proofread_core_eager, dynamic=False)
        except Exception:
            _COMPILE_DISABLED = True
            _COMPILED_PROOFREAD_CORE = _proofread_core_eager
    return _COMPILED_PROOFREAD_CORE


# ---------------------------------------------------------------------------
# IDEA-104-ISO & ABL-104-SINGLE: Matched-projection Kinetic Proofreading (M=3 vs M=1)
# ---------------------------------------------------------------------------
class IsoKineticProofreadingAttention(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        n_stages: int = 3,
        use_dist_off: bool = True,
        use_abstention: bool = True,
    ):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_stages = n_stages
        self.use_dist_off = use_dist_off
        self.use_abstention = use_abstention
        self.use_flash_triton = True
        self.flash_dot_prec = "tf32"
        self.flash_variant = "legacy"
        self.flash_tiles = (64, 64, 64, 32)
        self.flash_launch = (4, 2, 4, 2)
        # Matched Q/K/V/O projection dimensions with standard attention: (1 + n_stages) * d_s == head_dim (+ 2*H*M scalar rates)
        assert self.head_dim % (1 + n_stages) == 0, f"head_dim={self.head_dim} not divisible by {1 + n_stages}"
        self.d_s = self.head_dim // (1 + n_stages)
        total_qk = self.n_heads * (1 + n_stages) * self.d_s  # == cfg.d_model!
        self.q_proj = nn.Linear(cfg.d_model, total_qk, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, total_qk, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.gamma0_raw = nn.Parameter(torch.full((1, self.n_heads, n_stages, 1, 1), -1.0))
        if use_dist_off:
            self.gamma1_raw = nn.Parameter(torch.full((1, self.n_heads, n_stages, 1, 1), 0.0))
        cos, sin = precompute_rope(self.d_s, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.float32)),
            persistent=False,
        )

    def _proofread_core(
        self,
        q0: torch.Tensor,
        k0: torch.Tensor,
        qm: torch.Tensor,
        km: torch.Tensor,
        v: torch.Tensor,
        gamma0_raw: torch.Tensor,
        gamma1_raw: Optional[torch.Tensor],
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        return _proofread_core_eager(
            q0, k0, qm, km, v, gamma0_raw, gamma1_raw, causal_mask,
            self.n_stages, self.d_s, self.use_dist_off, self.use_abstention,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, T, D = x.shape
        H, M, Ds, Dh = self.n_heads, self.n_stages, self.d_s, self.head_dim

        q_all = self.q_proj(x).view(B, T, H, 1 + M, Ds).permute(0, 2, 3, 1, 4).float()
        k_all = self.k_proj(x).view(B, T, H, 1 + M, Ds).permute(0, 2, 3, 1, 4).float()
        v = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2).float()

        q0 = apply_rope(q_all[:, :, 0], self.rope_cos, self.rope_sin)
        k0 = apply_rope(k_all[:, :, 0], self.rope_cos, self.rope_sin)
        qm = q_all[:, :, 1:]
        km = k_all[:, :, 1:]
        cmask = self.causal_mask[:T, :T]
        g1_raw = self.gamma1_raw if self.use_dist_off else None

        if (
            self.use_flash_triton
            and q0.is_cuda
            and self.n_stages == 3
            and self.use_abstention
            and self.d_s == 16
            and self.head_dim == 64
        ):
            from lab.flash_kpa import HAS_TRITON, flash_kpa_triton
            if HAS_TRITON:
                g0 = F.softplus(self.gamma0_raw.float()) + 1e-3
                if self.use_dist_off:
                    g1 = F.softplus(self.gamma1_raw.float())
                    prec = self.flash_dot_prec
                else:
                    g1 = torch.zeros_like(g0)
                    prec = "ieee"
                out_h = flash_kpa_triton(q0, k0, qm, km, v, g0, g1, dot_prec=prec,
                                         variant=self.flash_variant, tiles=self.flash_tiles,
                                         launch=self.flash_launch)
                out = out_h.transpose(1, 2).contiguous().view(B, T, D)
                return self.out_proj(out.to(orig_dtype))

        if self.training and T >= 384:
            out_h = checkpoint(
                self._proofread_core,
                q0, k0, qm, km, v, self.gamma0_raw, g1_raw, cmask,
                use_reentrant=False,
            )
        else:
            out_h = self._proofread_core(q0, k0, qm, km, v, self.gamma0_raw, g1_raw, cmask)

        out = out_h.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out.to(orig_dtype))


@register_idea(
    "IDEA-104-ISO",
    "速度論的校正・多段解離注意（射影行列サイズ一致 M=3）",
    component="Inference_Dynamics",
    slot="Attention",
)
def build_idea_104_iso(cfg: ModelConfig, layer_idx: int = 0):
    return IsoKineticProofreadingAttention(cfg, n_stages=3, use_dist_off=True, use_abstention=True)


@register_idea(
    "ABL-104-SINGLE",
    "対照：単段有理校正注意（M=1・射影行列サイズ一致）",
    component="Ablation",
    slot="Attention",
)
def build_abl_104_single(cfg: ModelConfig, layer_idx: int = 0):
    return IsoKineticProofreadingAttention(cfg, n_stages=1, use_dist_off=True, use_abstention=True)


@register_idea(
    "ABL-104-NODIST",
    "対照：多段校正・距離解離なし（gamma1=0・定数解離のみ）",
    component="Ablation",
    slot="Attention",
)
def build_abl_104_nodist(cfg: ModelConfig, layer_idx: int = 0):
    return IsoKineticProofreadingAttention(cfg, n_stages=3, use_dist_off=False, use_abstention=True)


@register_idea(
    "ABL-104-NOABST",
    "対照：多段校正・棄却なし（行正規化版・E_free除去）",
    component="Ablation",
    slot="Attention",
)
def build_abl_104_noabst(cfg: ModelConfig, layer_idx: int = 0):
    return IsoKineticProofreadingAttention(cfg, n_stages=3, use_dist_off=True, use_abstention=False)


# ---------------------------------------------------------------------------
# ABL-104-GATE: Standard Softmax + Query-Controlled Value Abstention Gate
# ---------------------------------------------------------------------------
class QueryGatedAbstentionAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.gate_proj = nn.Linear(cfg.d_model, self.n_heads, bias=True)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        nn.init.constant_(self.gate_proj.bias, 1.0)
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
        # Query-controlled abstention gate (cf. arXiv:2609.22005)
        gate = torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1).to(out.dtype)
        out = out * gate
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))


@register_idea(
    "ABL-104-GATE",
    "対照：標準Softmax＋クエリ制御棄却ゲート（ヘッド単位・2609.22005型）",
    component="Ablation",
    slot="Attention",
)
def build_abl_104_gate(cfg: ModelConfig, layer_idx: int = 0):
    return QueryGatedAbstentionAttention(cfg)


# ---------------------------------------------------------------------------
# ABL-104-ELMGATE: Elementwise Gated Attention (Qiu et al., NeurIPS 2025 / Qwen3-Next G1)
# ---------------------------------------------------------------------------
class ElementwiseGatedAttention(nn.Module):
    """Standard Softmax SDPA + elementwise query-dependent sigmoid gate (G1 position,
    Qiu et al. NeurIPS 2025, 'Gated Attention for Large Language Models' / Qwen3-Next).
    Applies sigmoid(W_g x) elementwise to every head_dim channel of the SDPA output.
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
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
        gate = torch.sigmoid(self.gate_proj(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2).to(out.dtype)
        out = out * gate
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))


@register_idea(
    "ABL-104-ELMGATE",
    "対照：標準Softmax＋次元ごとシグモイドゲート（QiuらNeurIPS 2025 / Qwen3-Next G1型）",
    component="Ablation",
    slot="Attention",
)
def build_abl_104_elmgate(cfg: ModelConfig, layer_idx: int = 0):
    return ElementwiseGatedAttention(cfg)


# ---------------------------------------------------------------------------
# ABL-020-GQA & ABL-020-LINEAR: Controls for Quantum Darwinism GQA
# ---------------------------------------------------------------------------
class PureGQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, linear_head_mix: bool = False):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.group_size = min(4, self.n_heads)
        while self.n_heads % self.group_size != 0:
            self.group_size -= 1
        self.n_kv_heads = self.n_heads // self.group_size
        self.linear_head_mix = linear_head_mix
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        if linear_head_mix:
            # Learnable cross-head linear mixing matrix within each KV group (identity init)
            eye = torch.eye(self.group_size).unsqueeze(0).repeat(self.n_kv_heads, 1, 1)
            self.head_mix = nn.Parameter(eye)
        cos, sin = precompute_rope(self.head_dim, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, T, D = x.shape
        G, Hg, Dh = self.n_kv_heads, self.group_size, self.head_dim
        q = self.q_proj(x).view(B, T, self.n_heads, Dh).transpose(1, 2)
        k = self.k_proj(x).view(B, T, G, Dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, G, Dh).transpose(1, 2)

        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
        # Expand K, V across group heads for fast SDPA
        k_exp = k.unsqueeze(2).expand(B, G, Hg, T, Dh).reshape(B, self.n_heads, T, Dh)
        v_exp = v.unsqueeze(2).expand(B, G, Hg, T, Dh).reshape(B, self.n_heads, T, Dh)
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)  # [B, H, T, Dh]
        if self.linear_head_mix:
            out_g = out.view(B, G, Hg, T, Dh).float()
            out_g = torch.einsum("ghk,bgktd->bghtd", self.head_mix.float(), out_g)
            out = out_g.reshape(B, self.n_heads, T, Dh).to(orig_dtype)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D))


@register_idea(
    "ABL-020-GQA",
    "対照：純粋GQA（環境選択なし・IDEA-020と同じKV圧縮率）",
    component="Ablation",
    slot="Attention",
)
def build_abl_020_gqa(cfg: ModelConfig, layer_idx: int = 0):
    return PureGQAAttention(cfg, linear_head_mix=False)


@register_idea(
    "ABL-020-LINEAR",
    "対照：GQA＋ヘッド間線形混合（Talking/Knocking-Heads型）",
    component="Ablation",
    slot="Attention",
)
def build_abl_020_linear(cfg: ModelConfig, layer_idx: int = 0):
    return PureGQAAttention(cfg, linear_head_mix=True)


# ---------------------------------------------------------------------------
# IDEA-130-ISO & ABL-130-ORTHO: Low-rank Iso Stackelberg vs Ortho-Only Control
# ---------------------------------------------------------------------------
class IsoStackelbergBilevelBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, enable_lookahead: bool = True, rank: int = 16):
        super().__init__()
        self.d_model = cfg.d_model
        self.enable_lookahead = enable_lookahead
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = StandardCausalAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = StandardSwiGLUFFN(cfg)
        self.gamma_raw = nn.Parameter(torch.zeros(1))
        if enable_lookahead:
            r = min(rank, cfg.d_model // 4)
            self.w_down = nn.Linear(cfg.d_model, r, bias=False)
            self.w_up = nn.Linear(r, cfg.d_model, bias=False)
            self.mu_raw = nn.Parameter(torch.zeros(1))
            self.eps_probe = 1e-2

    def _follower_best_response(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        phi_out = self.ffn(self.norm2(x + a)).float()
        a_f = a.float()
        a_hat = a_f / (a_f.norm(dim=-1, keepdim=True) + 1e-6)
        gamma = F.softplus(self.gamma_raw.float())
        coef = gamma / (1.0 + gamma)
        proj = (phi_out * a_hat).sum(dim=-1, keepdim=True) * a_hat
        return (phi_out - coef * proj).to(x.dtype)

    def forward(self, x: torch.Tensor, prev_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_dtype = x.dtype
        a0 = self.attn(self.norm1(x))
        if not self.enable_lookahead:
            f0 = self._follower_best_response(x, a0)
            return x + a0 + f0

        a0_f = a0.float()
        a_hat0 = a0_f / (a0_f.norm(dim=-1, keepdim=True) + 1e-6)
        f0 = self._follower_best_response(x, a0)
        f_eps = self._follower_best_response(x, (a0_f + self.eps_probe * a_hat0).to(orig_dtype))
        df_dir = (f_eps.float() - f0.float()) / self.eps_probe

        w_f0 = self.w_up(self.w_down(f0)).float()
        w_a0 = self.w_up(self.w_down(a0)).float()
        dir_gain = torch.tanh((w_a0 * df_dir).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model))
        mu = 0.25 * torch.tanh(self.mu_raw.float())
        a_star = (a0_f + mu * (w_f0 + dir_gain * a_hat0)).to(orig_dtype)
        f_star = self._follower_best_response(x, a_star)
        return x + a_star + f_star


@register_idea(
    "IDEA-130-ISO",
    "シュタッケルベルク二段階最適反応ブロック（低ランク版）",
    component="Residual_Topology",
    slot="Block",
)
def build_idea_130_iso(cfg: ModelConfig, layer_idx: int = 0):
    return IsoStackelbergBilevelBlock(cfg, enable_lookahead=True, rank=16)


@register_idea(
    "ABL-130-ORTHO",
    "対照：FFNランク1直交化のみ（先読みプローブなし）",
    component="Ablation",
    slot="Block",
)
def build_abl_130_ortho(cfg: ModelConfig, layer_idx: int = 0):
    return IsoStackelbergBilevelBlock(cfg, enable_lookahead=False)
