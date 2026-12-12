"""Batch 2 Clean-9 Plugins (Attention / Block / Inference_Dynamics):
  - IDEA-020: 量子ダーウィニズム・マルチヘッド環境選択（Einselection）GQA注意機構
  - IDEA-025: 結晶転位バーガース・ベクトル2次元塑性格子注意機構
  - IDEA-130: シュタッケルベルク先手・後手二段階最適反応ブロック
  - IDEA-104: ホップフィールド＝ニニオ速度論的校正（Kinetic Proofreading）多段解離推論機構
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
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


# ---------------------------------------------------------------------------
# IDEA-020: 量子ダーウィニズム・マルチヘッド環境選択（Einselection）GQA注意機構
# ---------------------------------------------------------------------------
class QuantumDarwinismGQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        # Group size H_g = 4 when n_heads >= 4 (so all heads in a group compete on shared KV)
        self.group_size = min(4, self.n_heads)
        while self.n_heads % self.group_size != 0:
            self.group_size -= 1
        self.n_kv_heads = self.n_heads // self.group_size
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Learnable gamma in (0, 1/H_g)
        self.gamma_logit = nn.Parameter(torch.zeros(self.n_kv_heads))
        cos, sin = precompute_rope(self.head_dim, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, T, D = x.shape
        G, Hg, Dh = self.n_kv_heads, self.group_size, self.head_dim

        q = self.q_proj(x).view(B, T, self.n_heads, Dh).transpose(1, 2)  # [B, H, T, Dh]
        k = self.k_proj(x).view(B, T, G, Dh).transpose(1, 2)             # [B, G, T, Dh]
        v = self.v_proj(x).view(B, T, G, Dh).transpose(1, 2)             # [B, G, T, Dh]

        q = apply_rope(q, self.rope_cos, self.rope_sin).view(B, G, Hg, T, Dh).float()
        k = apply_rope(k, self.rope_cos, self.rope_sin).float()          # [B, G, T, Dh]
        v = v.float()                                                     # [B, G, T, Dh]

        # Standard causal attention weights per head in group: [B, G, Hg, T, T]
        scores = torch.einsum("bghtd,bgsd->bghts", q, k) / math.sqrt(Dh)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        alpha = F.softmax(scores, dim=-1)  # [B, G, Hg, T, T]

        # Unit query vectors q_hat: [B, G, Hg, T, Dh]
        q_hat = q / (q.norm(dim=-1, keepdim=True) + 1e-6)

        # gamma in (0, 1/Hg): [1, G, 1, 1, 1]
        gamma = (torch.sigmoid(self.gamma_logit.float()) / float(Hg)).view(1, G, 1, 1, 1)

        # Sum of other heads' attention weights at each (t, j):
        # sum_{h' != h} alpha^{(h')} = sum_all - alpha^{(h)}
        alpha_sum = alpha.sum(dim=2, keepdim=True)  # [B, G, 1, T, T]
        alpha_other_sum = alpha_sum - alpha         # [B, G, Hg, T, T]

        # Term 1: sum_j alpha^{(h)}_{t,j} * (1 - gamma * sum_{h' != h} alpha^{(h')}_{t,j}) * v_j
        eff_w = alpha * (1.0 - gamma * alpha_other_sum)  # [B, G, Hg, T, T]
        term1 = torch.einsum("bghts,bgsd->bghtd", eff_w, v)

        # Term 2: gamma * sum_{h' != h} [ sum_j alpha^{(h)}_{t,j} * alpha^{(h')}_{t,j} * s^{(h')}_{t,j} ] * q_hat^{(h')}_t
        # where s^{(h')}_{t,j} = <q_hat^{(h')}_t, v_j>
        s = torch.einsum("bghtd,bgsd->bghts", q_hat, v)      # [B, G, Hg, T, T]
        a_s = alpha * s                                      # [B, G, Hg, T, T]
        # Pairwise head coupling C_{t, h, h'} = sum_j alpha^{(h)}_{t,j} * (alpha^{(h')}_{t,j} * s^{(h')}_{t,j})
        C = torch.einsum("bghts,bgkts->bghtk", alpha, a_s)   # [B, G, Hg, T, Hg]
        eye_mask = torch.eye(Hg, device=x.device, dtype=torch.bool).view(1, 1, Hg, 1, Hg)
        C = C.masked_fill(eye_mask, 0.0)
        term2 = gamma * torch.einsum("bghtk,bgktd->bghtd", C, q_hat)

        y = (term1 + term2).reshape(B, self.n_heads, T, Dh).transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(y.to(orig_dtype))


@register_idea(
    "IDEA-020",
    "量子ダーウィニズム・マルチヘッド環境選択（Einselection）GQA注意機構",
    component="Attention",
)
def build_idea_020(cfg: ModelConfig, layer_idx: int = 0):
    return QuantumDarwinismGQAAttention(cfg)


# ---------------------------------------------------------------------------
# IDEA-025: 結晶転位バーガース・ベクトル2次元塑性格子注意機構
# ---------------------------------------------------------------------------
class BurgersVector2DLatticeAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Per-head local rotation omega_t and 2D slip vector u_t
        self.omega_proj = nn.Linear(cfg.d_model, self.n_heads, bias=True)
        self.beta_proj = nn.Linear(cfg.d_model, 2 * self.n_heads, bias=True)
        # Learnable slip deadzone threshold tau > 0 and elastic potential weights lambda_1, lambda_2 > 0
        self.tau_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 2), -1.0))
        self.lam1_raw = nn.Parameter(torch.zeros(1, self.n_heads, 1, 1))
        self.lam2_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), -1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2).float()  # [B, H, T, Dh]
        k = k.transpose(1, 2).float()
        v = v.transpose(1, 2).float()

        # Exact loop-free SO(2) cumulative frame E_t via commutative cumulative angle Theta_t
        omega = math.pi * torch.tanh(self.omega_proj(x).transpose(1, 2).float())  # [B, H, T]
        theta = torch.cumsum(omega, dim=-1)  # [B, H, T]
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        # Sparse 2D plastic slip beta_t = sign(u_t) * ReLU(|u_t| - tau)
        u = self.beta_proj(x).view(B, T, H, 2).transpose(1, 2).float()  # [B, H, T, 2]
        tau = F.softplus(self.tau_raw.float())
        beta = torch.sign(u) * F.relu(u.abs() - tau)
        # Step vector in local frame: [1 + beta_0, beta_1]
        step_x = 1.0 + beta[..., 0]
        step_y = beta[..., 1]
        # Rotate by E_t = [[cos, -sin], [sin, cos]] and cumsum to get 2D coordinates r_t
        dr_x = cos_t * step_x - sin_t * step_y
        dr_y = sin_t * step_x + cos_t * step_y
        r_x = torch.cumsum(dr_x, dim=-1)  # [B, H, T]
        r_y = torch.cumsum(dr_y, dim=-1)  # [B, H, T]

        # Relative displacement d_{t,s} = r_t - r_s: [B, H, T, T]
        dx = r_x.unsqueeze(-1) - r_x.unsqueeze(-2)
        dy = r_y.unsqueeze(-1) - r_y.unsqueeze(-2)
        dist_sq = dx * dx + dy * dy
        # Projection along current tangent e_{1,t} = [cos_t, sin_t]
        proj_e1 = dx * cos_t.unsqueeze(-1) + dy * sin_t.unsqueeze(-1)

        lam1 = F.softplus(self.lam1_raw.float())
        lam2 = F.softplus(self.lam2_raw.float())
        phi = -0.5 * lam1 * torch.log1p(dist_sq) + lam2 * (proj_e1 * proj_e1) / (1.0 + dist_sq)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh) + phi
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out.to(orig_dtype))


@register_idea(
    "IDEA-025",
    "結晶転位バーガース・ベクトル2次元塑性格子注意機構",
    component="Attention",
)
def build_idea_025(cfg: ModelConfig, layer_idx: int = 0):
    return BurgersVector2DLatticeAttention(cfg)


# ---------------------------------------------------------------------------
# IDEA-130: シュタッケルベルク先手・後手二段階最適反応ブロック
# ---------------------------------------------------------------------------
class StackelbergBilevelBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = StandardCausalAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = StandardSwiGLUFFN(cfg)
        # Sherman-Morrison orthogonality penalty gamma > 0
        self.gamma_raw = nn.Parameter(torch.zeros(1))
        # Leader commitment gain matrix W_L (initialized small) and step mu
        self.w_leader = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.mu_raw = nn.Parameter(torch.zeros(1))
        self.eps_probe = 1e-2

    def _follower_best_response(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # f*(a) = (I - (gamma / (1 + gamma)) * a_hat a_hat^T) phi(x + a)
        phi_out = self.ffn(self.norm2(x + a)).float()
        a_f = a.float()
        a_hat = a_f / (a_f.norm(dim=-1, keepdim=True) + 1e-6)
        gamma = F.softplus(self.gamma_raw.float())
        coef = gamma / (1.0 + gamma)
        proj = (phi_out * a_hat).sum(dim=-1, keepdim=True) * a_hat
        return (phi_out - coef * proj).to(x.dtype)

    def forward(self, x: torch.Tensor, prev_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_dtype = x.dtype
        # 1. Initial leader attention output a_0
        a0 = self.attn(self.norm1(x))
        a0_f = a0.float()
        a_hat0 = a0_f / (a0_f.norm(dim=-1, keepdim=True) + 1e-6)

        # 2. Directional Jacobian sensitivity probe (forward finite-diff along a_hat0)
        f0 = self._follower_best_response(x, a0)
        f_eps = self._follower_best_response(x, (a0_f + self.eps_probe * a_hat0).to(orig_dtype))
        df_dir = (f_eps.float() - f0.float()) / self.eps_probe

        # 3. Leader commitment update a*
        w_f0 = self.w_leader(f0).float()
        w_a0 = self.w_leader(a0).float()
        dir_gain = torch.tanh((w_a0 * df_dir).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model))
        mu = 0.25 * torch.tanh(self.mu_raw.float())
        a_star = (a0_f + mu * (w_f0 + dir_gain * a_hat0)).to(orig_dtype)

        # 4. Follower committed best response and residual update
        f_star = self._follower_best_response(x, a_star)
        return x + a_star + f_star


@register_idea(
    "IDEA-130",
    "シュタッケルベルク先手・後手二段階最適反応ブロック",
    component="Residual_Topology",
    slot="Block",
)
def build_idea_130(cfg: ModelConfig, layer_idx: int = 0):
    return StackelbergBilevelBlock(cfg)


# ---------------------------------------------------------------------------
# IDEA-104: ホップフィールド＝ニニオ速度論的校正（Kinetic Proofreading）多段解離推論機構
# ---------------------------------------------------------------------------
class KineticProofreadingAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, n_stages: int = 3):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_stages = n_stages
        # Stage 0 (initial binding) + M=3 proofreading checkpoints, each with compact subspace dim d_s
        self.d_s = max(8, self.head_dim // 2)
        total_qk = self.n_heads * (1 + n_stages) * self.d_s
        self.q_proj = nn.Linear(cfg.d_model, total_qk, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, total_qk, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Positive basal dissociation gamma_0 and mismatch gain gamma_1 per head & stage
        self.gamma0_raw = nn.Parameter(torch.full((1, self.n_heads, n_stages, 1, 1), -1.0))
        self.gamma1_raw = nn.Parameter(torch.full((1, self.n_heads, n_stages, 1, 1), 0.0))
        cos, sin = precompute_rope(self.d_s, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, T, D = x.shape
        H, M, Ds, Dh = self.n_heads, self.n_stages, self.d_s, self.head_dim

        q_all = self.q_proj(x).view(B, T, H, 1 + M, Ds).permute(0, 2, 3, 1, 4).float()  # [B, H, 1+M, T, Ds]
        k_all = self.k_proj(x).view(B, T, H, 1 + M, Ds).permute(0, 2, 3, 1, 4).float()
        v = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2).float()                    # [B, H, T, Dh]

        # Apply RoPE to initial binding stage (stage 0) for positional awareness
        q0 = apply_rope(q_all[:, :, 0], self.rope_cos, self.rope_sin)
        k0 = apply_rope(k_all[:, :, 0], self.rope_cos, self.rope_sin)

        causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.float32))  # 1 where j <= t

        # Initial binding rate k_0(t, j) >= 0
        k0_rate = F.softplus(torch.matmul(q0, k0.transpose(-2, -1)) / math.sqrt(Ds)) * causal_mask  # [B, H, T, T]

        # Proofreading stages m=1..M
        qm = q_all[:, :, 1:]  # [B, H, M, T, Ds]
        km = k_all[:, :, 1:]  # [B, H, M, T, Ds]
        dot_m = torch.einsum("bhmtd,bhmsd->bhmts", qm, km)
        k_plus = F.softplus(dot_m / math.sqrt(Ds)) + 1e-4

        # Normalized squared mismatch distance ||q_m - k_m||^2 / Ds
        q_sq = (qm * qm).sum(dim=-1, keepdim=True)             # [B, H, M, T, 1]
        k_sq = (km * km).sum(dim=-1).unsqueeze(-2)             # [B, H, M, 1, T]
        dist_sq = (q_sq + k_sq - 2.0 * dot_m).clamp_min(0.0) / float(Ds)

        gamma0 = F.softplus(self.gamma0_raw.float()) + 1e-3
        gamma1 = F.softplus(self.gamma1_raw.float())
        k_off = gamma0 + gamma1 * dist_sq

        denom = k_plus + k_off  # [B, H, M, T, T]
        eta = k_plus / denom    # Stage pass probability in (0, 1)

        # Cumulative pass probability prod_{l=1}^m eta^{(l)}
        cum_eta = torch.cumprod(eta, dim=2)  # [B, H, M, T, T]
        # Intermediate sequestration load L_{t,j} = sum_{m=1}^M (prod_{l<=m} eta^{(l)}) / (k_+^{(m)} + k_off^{(m)})
        L_load = (cum_eta / denom).sum(dim=2) * causal_mask  # [B, H, T, T]

        # Free query pool conservation: E_free(t) = 1 / (1 + sum_{j<=t} k_0(t,j) * L_{t,j})
        E_free = 1.0 / (1.0 + (k0_rate * L_load).sum(dim=-1, keepdim=True))  # [B, H, T, 1]

        # Completed proofreading flux Phi_{t,j} (naturally -> 0 when all keys mismatch; no sink needed)
        phi = E_free * k0_rate * cum_eta[:, :, -1] * causal_mask  # [B, H, T, T]
        out = torch.matmul(phi, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out.to(orig_dtype))


@register_idea(
    "IDEA-104",
    "ホップフィールド＝ニニオ速度論的校正（Kinetic Proofreading）多段解離推論機構",
    component="Inference_Dynamics",
    slot="Attention",
)
def build_idea_104(cfg: ModelConfig, layer_idx: int = 0):
    return KineticProofreadingAttention(cfg)
