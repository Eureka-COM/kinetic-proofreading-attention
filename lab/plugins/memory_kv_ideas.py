"""Batch 2 Clean-9 Plugins (Memory_KV — 5 ideas):
  - IDEA-074: 重力波クリストドゥールー非線形記憶効果（ボンダ放射フラックス永久計量剪断）KVメモリ
  - IDEA-055: 完全非対称単純排他過程（TASEP）渋滞相転移・衝撃波メモリ輸送
  - IDEA-010: 量子複製不可能（No-Cloning）ベル測定テレポーテーションKV記憶
  - IDEA-073: ガウス・ワインガルテン第二基本形式（超曲面主曲率焦点半径）シェイプ作用素KVメモリ
  - IDEA-135: 大槻＝巌佐の二次評判ダイナミクス（間接互恵性）による因果KV信用淘汰メモリ
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lab.model import ModelConfig, precompute_rope, apply_rope
from lab.registry import register_idea


# ---------------------------------------------------------------------------
# IDEA-074: 重力波クリストドゥールー非線形記憶効果（永久SPD計量剪断）KVメモリ
# ---------------------------------------------------------------------------
class ChristodoulouGWMemoryKV(nn.Module):
    def __init__(self, cfg: ModelConfig, rank: int = 16):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.rank = min(rank, self.head_dim)
        self.u_proj = nn.Linear(cfg.d_model, self.n_heads * self.rank, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_heads * self.rank, bias=False)
        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.rank, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Decay parameters & Bondi news coupling
        self.gamma_rad_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 0.85))  # sigmoid ~ 0.70
        self.lam_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 2.5))         # sigmoid ~ 0.92
        self.eta_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1, 1), -1.5))
        self.kappa_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1, 1), 0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, T, D = x.shape
        H, r, Dh = self.n_heads, self.rank, self.head_dim
        device = x.device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            u = self.u_proj(x).view(B, T, H, r).transpose(1, 2).float()  # [B, H, T, r]
            k = self.k_proj(x).view(B, T, H, r).transpose(1, 2).float()
            q = self.q_proj(x).view(B, T, H, r).transpose(1, 2).float()
            v = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2).float()

            eye_r = torch.eye(r, device=device, dtype=torch.float32)

            # Instantaneous traceless radiation quadrupole source: (u u^T - (||u||^2/r) I) / (||u||^2 + 1)
            u_sq = (u * u).sum(dim=-1, keepdim=True)  # [B, H, T, 1]
            src = (u.unsqueeze(-1) * u.unsqueeze(-2) - (u_sq.unsqueeze(-1) / float(r)) * eye_r) / (u_sq.unsqueeze(-1) + 1.0)

            # Exact loop-free causal exponential decay matrix for H_t = gamma_rad * H_{t-1} + src_t
            idx = torch.arange(T, device=device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [T, T], diff[t, s] = t - s
            mask_tril = (diff >= 0).float()
            gamma_rad = torch.sigmoid(self.gamma_rad_raw.float()) * 0.9 + 0.05  # (0.05, 0.95)
            decay_h = (gamma_rad ** diff.clamp_min(0).view(1, 1, T, T)) * mask_tril  # [1, H, T, T]
            H_rad = torch.einsum("bhts,bhspq->bhtpq", decay_h.expand(B, H, T, T), src)  # [B, H, T, r, r]

            # Bondi news tensor N_t = H_t - H_{t-1} (strictly causal)
            H_prev = torch.cat([torch.zeros_like(H_rad[:, :, :1]), H_rad[:, :, :-1]], dim=2)
            N_news = H_rad - H_prev

            # Traceless quadratic flux: N_t^2 - (tr(N_t^2)/r) I (rectifies zero-mean oscillations!)
            N2 = torch.matmul(N_news, N_news)
            tr_N2 = N2.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
            flux = N2 - (tr_N2 / float(r)) * eye_r

            # Undamped permanent traceless shear memory M_t = sum_{tau<=t} eta * flux_tau
            eta = F.softplus(self.eta_raw.float())
            M_perm = eta * torch.cumsum(flux, dim=2)  # [B, H, T, r, r]

            # Bounded unimodular SPD metric G_t = exp(M_tilde_t), det(G_t) == 1
            frob_sq = (M_perm * M_perm).sum(dim=(-2, -1), keepdim=True)
            kappa = F.softplus(self.kappa_raw.float()) * 0.5
            M_tilde = kappa * M_perm / torch.sqrt(frob_sq / float(r) + 1.0)
            G_t = torch.linalg.matrix_exp(M_tilde)  # [B, H, T, r, r], fp32 safe

            # Deformed query q_def_t = G_t q_t
            q_def = torch.einsum("bhtpq,bhtq->bhtp", G_t, q) / math.sqrt(r)

            # Standard exponentially decaying linear KV state readout: o_t = sum_{s<=t} lam^{t-s} <k_s, G_t q_t> v_s
            lam = torch.sigmoid(self.lam_raw.float()) * 0.98 + 0.01  # (0.01, 0.99)
            decay_s = (lam ** diff.clamp_min(0).view(1, 1, T, T)) * mask_tril
            # Normalize k for stable linear attention magnitude
            k_n = F.normalize(k, dim=-1)
            q_n = F.normalize(q_def, dim=-1) * q_def.norm(dim=-1, keepdim=True).tanh()
            attn_lin = torch.matmul(q_n, k_n.transpose(-2, -1)) * decay_s
            norm_denom = attn_lin.abs().sum(dim=-1, keepdim=True).clamp_min(1.0)
            out = torch.matmul(attn_lin / norm_denom, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out.to(orig_dtype))


@register_idea(
    "IDEA-074",
    "重力波クリストドゥールー非線形記憶効果（永久計量剪断）KVメモリ",
    component="Memory_KV",
)
def build_idea_074(cfg: ModelConfig, layer_idx: int = 0):
    return ChristodoulouGWMemoryKV(cfg)


# ---------------------------------------------------------------------------
# IDEA-055: 完全非対称単純排他過程（TASEP）渋滞相転移・衝撃波メモリ輸送
# ---------------------------------------------------------------------------
class TASEPShockwaveMemoryKV(nn.Module):
    def __init__(self, cfg: ModelConfig, n_sites: int = 12):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_sites = n_sites
        self.alpha_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.beta_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        # Initialize alpha/beta around moderate flow regime
        nn.init.zeros_(self.alpha_proj.bias)
        nn.init.zeros_(self.beta_proj.bias)

    def _scan_tasep(self, alpha: torch.Tensor, beta: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # alpha, beta, v: [B, T, D] in fp32
        B, T, D = alpha.shape
        S = self.n_sites
        rho = torch.zeros(B, S, D, device=alpha.device, dtype=torch.float32)
        P = torch.zeros(B, S, D, device=alpha.device, dtype=torch.float32)
        outs = []
        eps = 1e-4
        for t in range(T):
            a_t = alpha[:, t]  # [B, D]
            b_t = beta[:, t]   # [B, D]
            v_t = v[:, t]      # [B, D]

            # Excluded-volume nonlinear fluxes:
            # J_0 = alpha_t * (1 - rho_0), J_s = rho_{s-1} * (1 - rho_s), J_S = beta_t * rho_{S-1}
            j0 = (a_t * (1.0 - rho[:, 0])).unsqueeze(1)               # [B, 1, D]
            j_mid = rho[:, :-1] * (1.0 - rho[:, 1:])                  # [B, S-1, D]
            j_end = (b_t * rho[:, -1]).unsqueeze(1)                   # [B, 1, D]
            J_in = torch.cat([j0, j_mid], dim=1)                      # [B, S, D]
            J_out = torch.cat([j_mid, j_end], dim=1)                  # [B, S, D]

            # Feature velocity u_s = P_s / (rho_s + eps), u_0 = v_t
            u_curr = P / (rho + eps)                                  # [B, S, D]
            u_in = torch.cat([v_t.unsqueeze(1), u_curr[:, :-1]], dim=1)

            # Conservation updates (0 <= rho <= 1 preserved mathematically)
            rho = (rho + J_in - J_out).clamp(0.0, 1.0)
            P = P + J_in * u_in - J_out * u_curr

            ejected = j_end.squeeze(1) * u_curr[:, -1]                # [B, D]
            mean_shock = P.mean(dim=1)                                # [B, D]
            outs.append(torch.cat([ejected, mean_shock], dim=-1))     # [B, 2D]
        return torch.stack(outs, dim=1)                               # [B, T, 2D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        alpha = torch.sigmoid(self.alpha_proj(x).float())
        beta = torch.sigmoid(self.beta_proj(x).float())
        v = self.v_proj(x).float()
        if self.training:
            feat = checkpoint(self._scan_tasep, alpha, beta, v, use_reentrant=False)
        else:
            feat = self._scan_tasep(alpha, beta, v)
        return self.out_proj(feat.to(orig_dtype))


@register_idea(
    "IDEA-055",
    "完全非対称単純排他過程（TASEP）渋滞相転移・衝撃波メモリ輸送",
    component="Memory_KV",
)
def build_idea_055(cfg: ModelConfig, layer_idx: int = 0):
    return TASEPShockwaveMemoryKV(cfg)


# ---------------------------------------------------------------------------
# IDEA-010: 量子複製不可能（No-Cloning）ベル測定テレポーテーションKV記憶
# ---------------------------------------------------------------------------
class NoCloningBellTeleportKV(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        assert self.head_dim % 4 == 0, "head_dim must be multiple of 4 for quaternion Pauli basis"
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.gate_proj = nn.Linear(cfg.d_model, self.n_heads, bias=True)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Initialize transfer gate slightly conservative so stable early training
        nn.init.constant_(self.gate_proj.bias, -1.5)
        cos, sin = precompute_rope(self.head_dim, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # 4x4 real orthogonal anticommuting quaternion left-multiplication basis Sigma_0..Sigma_3
        s0 = torch.eye(4)
        s1 = torch.tensor([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=torch.float32)
        s2 = torch.tensor([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]], dtype=torch.float32)
        s3 = torch.tensor([[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.float32)
        self.register_buffer("sigma", torch.stack([s0, s1, s2, s3], dim=0), persistent=False)  # [4, 4, 4]

    def _apply_sigma_all(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., Dh] -> [..., 4, Dh] applying S_a = I_{Dh/4} (x) Sigma_a
        shape = x.shape[:-1]
        Dh = x.shape[-1]
        xb = x.reshape(*shape, Dh // 4, 4)
        # [..., Dh//4, 4] x [4(a), 4(out), 4(in)] -> [..., 4(a), Dh//4, 4(out)]
        out = torch.einsum("...nj,aij->...ani", xb, self.sigma)
        return out.reshape(*shape, 4, Dh)

    def _run_teleport(self, q: torch.Tensor, k_raw: torch.Tensor, v_raw: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        # q, k_raw, v_raw: [B, H, T, Dh] fp32; g: [B, H, T] fp32
        B, H, T, Dh = q.shape
        scale = 1.0 / math.sqrt(Dh)
        # Pre-apply S_a^T (here S_0^T=S_0, S_{1..3}^T=-S_{1..3}, so q^T S_a k = (S_a^T q)^T k)
        # Equivalent: transform q into 4 channels via S_a^T
        sigma_t = self.sigma.transpose(-1, -2)  # [4, 4, 4]
        qb = q.view(B, H, T, Dh // 4, 4)
        q_4 = torch.einsum("bhtnj,aij->bhtani", qb, sigma_t).reshape(B, H, T, 4, Dh)

        K_list = []
        V_list = []
        outs = []
        for t in range(T):
            q_t = q[:, :, t]        # [B, H, Dh]
            k_t = k_raw[:, :, t]    # [B, H, Dh]
            v_t = v_raw[:, :, t]    # [B, H, Dh]
            if t == 0:
                K_cur = k_t.unsqueeze(2)  # [B, H, 1, Dh]
                V_cur = v_t.unsqueeze(2)
                outs.append(v_t)
            else:
                # 4-channel Bell scores z_{t, i, a} = q_t^T S_a k_i / sqrt(Dh)
                # q_4_t: [B, H, 4, Dh], K_cur: [B, H, t, Dh] -> [B, H, t, 4]
                z = torch.einsum("bhad,bhid->bhia", q_4[:, :, t], K_cur) * scale
                lse = torch.logsumexp(z, dim=-1)                       # [B, H, t]
                beta = g[:, :, t].unsqueeze(-1) * F.softmax(lse, dim=-1)  # [B, H, t] in [0, 1]
                pi = F.softmax(z, dim=-1)                              # [B, H, t, 4]

                # Transform past values by sum_a pi_{t,i,a} S_a v_i
                V_4 = self._apply_sigma_all(V_cur)                     # [B, H, t, 4, Dh]
                V_rot = (pi.unsqueeze(-1) * V_4).sum(dim=-2)           # [B, H, t, Dh]
                migrated = (beta.unsqueeze(-1) * V_rot).sum(dim=-2)    # [B, H, Dh]

                # Destructive source erasure (No-Cloning conservation!)
                keep = (1.0 - beta).unsqueeze(-1)                      # [B, H, t, 1]
                K_erased = keep * K_cur
                V_erased = keep * V_cur

                v_new = v_t + migrated
                K_cur = torch.cat([K_erased, k_t.unsqueeze(2)], dim=2)
                V_cur = torch.cat([V_erased, v_new.unsqueeze(2)], dim=2)

                # Standard causal readout over updated non-cloned slots
                logits = torch.einsum("bhd,bhid->bhi", q_t, K_cur) * scale
                attn = F.softmax(logits, dim=-1)
                y_t = torch.einsum("bhi,bhid->bhd", attn, V_cur)
                outs.append(y_t)
        return torch.stack(outs, dim=2)  # [B, H, T, Dh]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), self.rope_cos, self.rope_sin).float()
        k = apply_rope(k.transpose(1, 2), self.rope_cos, self.rope_sin).float()
        v = v.transpose(1, 2).float()
        g = torch.sigmoid(self.gate_proj(x).transpose(1, 2).float())

        if self.training:
            out = checkpoint(self._run_teleport, q, k, v, g, use_reentrant=False)
        else:
            out = self._run_teleport(q, k, v, g)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out.to(orig_dtype))


@register_idea(
    "IDEA-010",
    "量子複製不可能（No-Cloning）ベル測定テレポーテーションKV記憶",
    component="Memory_KV",
)
def build_idea_010(cfg: ModelConfig, layer_idx: int = 0):
    return NoCloningBellTeleportKV(cfg)


# ---------------------------------------------------------------------------
# IDEA-073: ガウス・ワインガルテン第二基本形式（超曲面主曲率焦点半径）シェイプ作用素KVメモリ
# ---------------------------------------------------------------------------
class GaussWeingartenShapeKV(nn.Module):
    def __init__(self, cfg: ModelConfig, rank: int = 8):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.rank = min(rank, self.head_dim - 2)
        self.u_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.tau_proj = nn.Linear(cfg.d_model, self.n_heads, bias=True)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.gamma_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 2.2))  # ~0.90
        self.delta_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), -0.5))
        # Fixed initial orthonormal tangent frame E_0 [Dh, r] and normal N_0 [Dh]
        eye = torch.eye(self.head_dim)
        self.register_buffer("E0", eye[:, :self.rank].clone(), persistent=False)
        self.register_buffer("N0", eye[:, self.rank].clone(), persistent=False)

    def _scan_weingarten(self, u: torch.Tensor, v: torch.Tensor, q: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        # u, v, q: [B, H, T, Dh] fp32; tau: [B, H, T] fp32
        B, H, T, Dh = u.shape
        r = self.rank
        device = u.device
        E = self.E0.view(1, 1, Dh, r).expand(B, H, Dh, r).clone()
        N = self.N0.view(1, 1, Dh).expand(B, H, Dh).clone()
        II = torch.zeros(B, H, r, r, device=device, dtype=torch.float32)
        C = torch.zeros(B, H, r, Dh, device=device, dtype=torch.float32)
        eye_r = torch.eye(r, device=device, dtype=torch.float32).view(1, 1, r, r)

        gamma = torch.sigmoid(self.gamma_raw.float()) * 0.96 + 0.02
        delta_sq = (F.softplus(self.delta_raw.float()) + 0.15) ** 2
        II_list = []
        C_list = []
        q_tan_list = []
        eps = 1e-6

        for t in range(T):
            u_t = u[:, :, t]  # [B, H, Dh]
            v_t = v[:, :, t]
            q_t = q[:, :, t]

            # Decompose input into tangent u_1 in R^r and normal u_2 in R
            u1 = torch.einsum("bhdr,bhd->bhr", E, u_t)
            u2 = (N * u_t).sum(dim=-1)  # [B, H]

            # Weingarten rotation plane w_t = II u_1
            w = torch.einsum("bhij,bhj->bhi", II, u1)
            theta = torch.sqrt((w * w).sum(dim=-1, keepdim=True) + eps * eps)
            w_hat = w / theta
            cos_th = torch.cos(theta)  # [B, H, 1]
            sin_th = torch.sin(theta)

            # Exact orthogonal rotation of [E, N] preserving E^T E = I, E^T N = 0, ||N|| = 1
            Ew = torch.einsum("bhdr,bhr->bhd", E, w_hat)  # [B, H, Dh]
            E_next = E + Ew.unsqueeze(-1) * ((cos_th - 1.0).unsqueeze(-1) * w_hat.unsqueeze(-2)) + (
                sin_th.unsqueeze(-1) * N.unsqueeze(-1) * w_hat.unsqueeze(-2)
            )
            N_next = cos_th * N - sin_th * Ew
            E, N = E_next, N_next

            # Update symmetric shape operator II_t and value matrix C_t
            u1_sq = (u1 * u1).sum(dim=-1, keepdim=True).unsqueeze(-1)
            II = gamma * II + torch.tanh(u2).unsqueeze(-1).unsqueeze(-1) * (
                u1.unsqueeze(-1) * u1.unsqueeze(-2)
            ) / (u1_sq + 1.0)
            u_tan_new = torch.einsum("bhdr,bhd->bhr", E, u_t)
            C = gamma * C + (u_tan_new.unsqueeze(-1) * v_t.unsqueeze(-2)) / (u_tan_new.norm(dim=-1, keepdim=True).unsqueeze(-1) + 1.0)

            II_list.append(II)
            C_list.append(C)
            q_tan_list.append(torch.einsum("bhdr,bhd->bhr", E, q_t))

        # Batched focal caustic regularized resolvent readout (1 solve call in fp32, autocast disabled!)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            II_all = torch.stack(II_list, dim=2).float()          # [B, H, T, r, r]
            C_all = torch.stack(C_list, dim=2).float()            # [B, H, T, r, Dh]
            q_tan_all = torch.stack(q_tan_list, dim=2).float()    # [B, H, T, r]
            tau_all = torch.tanh(tau.float()) * 2.0               # [B, H, T]

            eye_bt = eye_r.unsqueeze(2).float()                   # [1, 1, 1, r, r]
            A = eye_bt - tau_all.unsqueeze(-1).unsqueeze(-1) * II_all
            rhs = torch.einsum("bhtij,bhtj->bhti", A, q_tan_all).float()
            mat = (torch.matmul(A, A) + delta_sq.float().unsqueeze(2) * eye_bt).float()
            z = torch.linalg.solve(mat, rhs.unsqueeze(-1)).squeeze(-1)  # [B, H, T, r]
            return torch.einsum("bhtrd,bhtr->bhtd", C_all, z)           # [B, H, T, Dh]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        u = self.u_proj(x).view(B, T, H, Dh).transpose(1, 2).float()
        v = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2).float()
        q = self.q_proj(x).view(B, T, H, Dh).transpose(1, 2).float()
        tau = self.tau_proj(x).transpose(1, 2).float()

        if self.training:
            out = checkpoint(self._scan_weingarten, u, v, q, tau, use_reentrant=False)
        else:
            out = self._scan_weingarten(u, v, q, tau)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out.to(orig_dtype))


@register_idea(
    "IDEA-073",
    "ガウス・ワインガルテン第二基本形式（超曲面主曲率焦点半径）シェイプ作用素KVメモリ",
    component="Memory_KV",
)
def build_idea_073(cfg: ModelConfig, layer_idx: int = 0):
    return GaussWeingartenShapeKV(cfg)


# ---------------------------------------------------------------------------
# IDEA-135: 大槻＝巌佐の二次評判ダイナミクス（間接互恵性）による因果KV信用淘汰メモリ
# ---------------------------------------------------------------------------
class IndirectReciprocityReputationKV(nn.Module):
    def __init__(self, cfg: ModelConfig, n_slots: int = 32):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_slots = n_slots
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.pred_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Reputation weight beta > 0, coherence gain gamma > 0, update step eta > 0
        self.beta_raw = nn.Parameter(torch.zeros(1, self.n_heads, 1))
        self.gamma_raw = nn.Parameter(torch.full((1, self.n_heads), 0.5))
        self.eta_raw = nn.Parameter(torch.full((1, self.n_heads, 1), -0.5))
        cos, sin = precompute_rope(self.head_dim, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _scan_reputation(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        # q, k, v, pred: [B, H, T, Dh] fp32
        B, H, T, Dh = q.shape
        M = self.n_slots
        device = q.device
        scale = 1.0 / math.sqrt(Dh)

        K_mem = torch.zeros(B, H, M, Dh, device=device, dtype=torch.float32)
        V_mem = torch.zeros(B, H, M, Dh, device=device, dtype=torch.float32)
        ell = torch.zeros(B, H, M, device=device, dtype=torch.float32)
        # Track active mask so empty slots are never attended before filled
        active = torch.zeros(B, H, M, device=device, dtype=torch.bool)
        s_bar = torch.zeros(B, H, device=device, dtype=torch.float32)

        beta = F.softplus(self.beta_raw.float())        # [1, H, 1]
        gamma = F.softplus(self.gamma_raw.float())      # [1, H]
        eta = F.softplus(self.eta_raw.float())          # [1, H, 1]
        outs = []

        for t in range(T):
            q_t = q[:, :, t]
            k_t = k[:, :, t]
            v_t = v[:, :, t]
            p_t = pred[:, :, t]

            if t == 0:
                # Insert first slot at index 0
                slot_oh = F.one_hot(torch.zeros(B, H, device=device, dtype=torch.long), M).float()
                K_mem = K_mem + slot_oh.unsqueeze(-1) * k_t.unsqueeze(2)
                V_mem = V_mem + slot_oh.unsqueeze(-1) * v_t.unsqueeze(2)
                active[:, :, 0] = True
                outs.append(v_t)
                continue

            # 1. Reputation-weighted causal attention (log-space exact equivalent of R^beta * exp(q.k/sqrt(d)))
            R = torch.sigmoid(ell)  # [B, H, M]
            scores = torch.einsum("bhd,bhmd->bhm", q_t, K_mem) * scale + beta * torch.log(R + 1e-5)
            scores = scores.masked_fill(~active, float("-inf"))
            alpha = F.softmax(scores, dim=-1)  # [B, H, M]
            y_t = torch.einsum("bhm,bhmd->bhd", alpha, V_mem)
            outs.append(y_t)

            # 2. Causal self-coherence signed score g_t in [-1, 1] (zero future info!)
            s_coh = F.cosine_similarity(y_t, p_t, dim=-1, eps=1e-6)  # [B, H]
            s_bar = 0.99 * s_bar + 0.01 * s_coh.detach()
            g_t = torch.tanh(gamma * (s_coh - s_bar))                # [B, H]

            # 3. Second-order reputation update (guilt-by-association negative penalty when g_t < 0)
            n_act = active.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            ell = ell + eta * g_t.unsqueeze(-1) * (alpha - 1.0 / n_act) * active.float()
            ell = ell.clamp(-8.0, 8.0)

            # 4. Evict lowest-reputation slot once full (or fill next empty slot)
            ell_new = (alpha * ell).sum(dim=-1)  # [B, H]
            if t < M:
                idx_rep = torch.full((B, H), t, device=device, dtype=torch.long)
                active[:, :, t] = True
            else:
                idx_rep = ell.argmin(dim=-1)  # [B, H]
            oh = F.one_hot(idx_rep, M).float()  # [B, H, M]
            keep = 1.0 - oh
            K_mem = keep.unsqueeze(-1) * K_mem + oh.unsqueeze(-1) * k_t.unsqueeze(2)
            V_mem = keep.unsqueeze(-1) * V_mem + oh.unsqueeze(-1) * v_t.unsqueeze(2)
            ell = keep * ell + oh * ell_new.unsqueeze(-1)

        return torch.stack(outs, dim=2)  # [B, H, T, Dh]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), self.rope_cos, self.rope_sin).float()
        k = apply_rope(k.transpose(1, 2), self.rope_cos, self.rope_sin).float()
        v = v.transpose(1, 2).float()
        pred = self.pred_proj(x).view(B, T, H, Dh).transpose(1, 2).float()

        if self.training:
            out = checkpoint(self._scan_reputation, q, k, v, pred, use_reentrant=False)
        else:
            out = self._scan_reputation(q, k, v, pred)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out.to(orig_dtype))


@register_idea(
    "IDEA-135",
    "大槻＝巌佐の二次評判ダイナミクス（間接互恵性）による因果KV信用淘汰メモリ",
    component="Memory_KV",
)
def build_idea_135(cfg: ModelConfig, layer_idx: int = 0):
    return IndirectReciprocityReputationKV(cfg)
