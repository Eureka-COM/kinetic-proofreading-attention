"""Flash-KPA: Exact SRAM-Tiled Fused Triton Forward & Backward Kernels for
Kinetic Proofreading Attention (IDEA-104-ISO, M=3, d_s=16, head_dim=64).

Key properties:
  - Zero O(T^2) HBM materialization (O(T) activation memory -> scales to 4k/8k+ context!)
  - Single-pass exact additive Michaelis-Menten denominator (no online softmax rescaling)
  - Exact closed-form tiled backward (separate dQ and dKV passes, zero atomic contention on dQ/dK/dV)
  - Mathematically identical to eager fp32 IsoKineticProofreadingAttention
"""
import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def _softplus_pt(x):
    return F.softplus(x)


def ref_closed_form_fwd_bwd(q0, k0, qm, km, v, gamma0, gamma1, dO):
    """Exact Python/PyTorch reference of our closed-form forward & backward equations
    for verifying mathematical identity against PyTorch autograd on CPU before Triton GPU runs.
    Shapes: q0,k0: [B,H,T,Ds], qm,km: [B,H,3,T,Ds], v,dO: [B,H,T,Dh], gamma0,gamma1: [1,H,3,1,1]
    """
    B, H, T, Ds = q0.shape
    inv_sqrt_ds = 1.0 / math.sqrt(Ds)
    inv_ds = 1.0 / float(Ds)
    cm = torch.tril(torch.ones(T, T, device=q0.device, dtype=torch.float32))

    # Forward
    s0 = torch.matmul(q0, k0.transpose(-2, -1)) * inv_sqrt_ds
    k0_rate = F.softplus(s0) * cm

    q1, q2, q3 = qm[:, :, 0], qm[:, :, 1], qm[:, :, 2]
    k1, k2, k3 = km[:, :, 0], km[:, :, 1], km[:, :, 2]
    g0_1, g0_2, g0_3 = gamma0[:, :, 0], gamma0[:, :, 1], gamma0[:, :, 2]
    g1_1, g1_2, g1_3 = gamma1[:, :, 0], gamma1[:, :, 1], gamma1[:, :, 2]

    def stage_fwd(q_m, k_m, g0_m, g1_m):
        dot = torch.matmul(q_m, k_m.transpose(-2, -1))
        kp = F.softplus(dot * inv_sqrt_ds) + 1e-4
        raw_d = (q_m * q_m).sum(-1, keepdim=True) + (k_m * k_m).sum(-1).unsqueeze(-2) - 2.0 * dot
        act = (raw_d > 0.0).float()
        dsq = raw_d.clamp_min(0.0) * inv_ds
        koff = g0_m + g1_m * dsq
        den = kp + koff
        eta = kp / den
        return dot, kp, act, dsq, koff, den, eta

    dot1, kp1, act1, dsq1, koff1, den1, eta1 = stage_fwd(q1, k1, g0_1, g1_1)
    dot2, kp2, act2, dsq2, koff2, den2, eta2 = stage_fwd(q2, k2, g0_2, g1_2)
    dot3, kp3, act3, dsq3, koff3, den3, eta3 = stage_fwd(q3, k3, g0_3, g1_3)

    S1 = eta1
    S2 = S1 * eta2
    S3 = S2 * eta3
    L = (S1 / den1 + S2 / den2 + S3 / den3) * cm
    den_row = 1.0 + (k0_rate * L).sum(-1, keepdim=True)
    E = 1.0 / den_row
    phi = E * k0_rate * S3 * cm
    O = torch.matmul(phi, v)

    # Closed-form backward
    D_row = (dO * O).sum(-1, keepdim=True)
    g_den = -E * D_row
    g_u = E * torch.matmul(dO, v.transpose(-2, -1)) * cm
    dv = torch.matmul(phi.transpose(-2, -1), dO)

    g_k0 = (g_u * S3 + g_den * L) * cm
    g_s0 = g_k0 * torch.sigmoid(s0) * inv_sqrt_ds
    dq0 = torch.matmul(g_s0, k0)
    dk0 = torch.matmul(g_s0.transpose(-2, -1), q0)

    g_L = g_den * k0_rate * cm
    g_S = g_u * k0_rate * cm

    def stage_bwd(g_S_in, S_prev, S_cur, eta_m, kp_m, koff_m, den_m, dot_m, act_m, dsq_m, q_m, k_m, g1_m):
        g_Sm = g_S_in + g_L / den_m
        g_eta = g_Sm * S_prev
        inv_den2 = 1.0 / (den_m * den_m)
        g_kp = (g_eta * koff_m - g_L * S_cur) * inv_den2
        g_koff = -(g_eta * kp_m + g_L * S_cur) * inv_den2
        g_S_out = g_Sm * eta_m

        g_g0 = g_koff.sum(dim=(0, 2, 3), keepdim=True)
        g_g1 = (g_koff * dsq_m).sum(dim=(0, 2, 3), keepdim=True)
        g_dist = g_koff * g1_m * act_m * inv_ds
        g_dot = g_kp * torch.sigmoid(dot_m * inv_sqrt_ds) * inv_sqrt_ds - 2.0 * g_dist
        dq_m = torch.matmul(g_dot, k_m) + 2.0 * g_dist.sum(-1, keepdim=True) * q_m
        dk_m = torch.matmul(g_dot.transpose(-2, -1), q_m) + 2.0 * g_dist.sum(-2).unsqueeze(-1) * k_m
        return g_S_out, dq_m, dk_m, g_g0, g_g1

    g_S, dq3, dk3, gg0_3, gg1_3 = stage_bwd(g_S, S2, S3, eta3, kp3, koff3, den3, dot3, act3, dsq3, q3, k3, g1_3)
    g_S, dq2, dk2, gg0_2, gg1_2 = stage_bwd(g_S, S1, S2, eta2, kp2, koff2, den2, dot2, act2, dsq2, q2, k2, g1_2)
    _,   dq1, dk1, gg0_1, gg1_1 = stage_bwd(g_S, 1.0, S1, eta1, kp1, koff1, den1, dot1, act1, dsq1, q1, k1, g1_1)

    dqm = torch.stack([dq1, dq2, dq3], dim=2)
    dkm = torch.stack([dk1, dk2, dk3], dim=2)
    gg0 = torch.stack([gg0_1, gg0_2, gg0_3], dim=2)
    gg1 = torch.stack([gg1_1, gg1_2, gg1_3], dim=2)
    return O, E, dq0, dk0, dqm, dkm, dv, gg0, gg1


if HAS_TRITON:
    @triton.jit
    def _tl_softplus(x):
        # Numerically stable softplus: max(x, 0) + log1p(exp(-|x|))
        ax = tl.abs(x)
        return tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-ax))

    @triton.jit
    def _tl_binding(x, FIXED: tl.constexpr):
        if FIXED:
            # log(1 + exp(x)) rounds to zero for x << 0 in FP32. The
            # normalized variant must preserve relative weights in this tail.
            e = tl.exp(-tl.abs(x))
            return tl.where(x < -8.0, e * (1.0 - 0.5 * e),
                            tl.maximum(x, 0.0) + tl.log(1.0 + e))
        return _tl_softplus(x)

    @triton.jit
    def _tl_sigmoid(x):
        return 1.0 / (1.0 + tl.exp(-x))

    @triton.jit
    def _tl_dot(a, b, USE_BF16: tl.constexpr, DOT_PREC: tl.constexpr):
        if USE_BF16:
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            return tl.dot(a, b, input_precision=DOT_PREC)

    @triton.jit
    def _flash_kpa_fwd_kernel(
        Q0, K0, Q1, K1, Q2, K2, Q3, K3, V,
        G0, G1, OUT, EFREE,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_eb, stride_eh, stride_et,
        T,
        INV_SQRT_DS: tl.constexpr,
        INV_DS: tl.constexpr,
        DS: tl.constexpr,
        DH: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT_PREC: tl.constexpr,
        USE_BF16: tl.constexpr,
        REUSE: tl.constexpr, FIXED: tl.constexpr,
        READ: tl.constexpr, SPAN: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        H = tl.num_programs(1)  # unused; we pass BH directly via flattened strides

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_ds = tl.arange(0, DS)
        offs_dh = tl.arange(0, DH)
        q_mask = offs_q < T

        # Base pointers for (b, h) using stride_qh (Q/K/V/OUT must be contiguous in [B*H, T, D])
        q_bh_off = pid_bh * stride_qh
        v_bh_off = pid_bh * stride_vh
        e_bh_off = pid_bh * stride_eh

        q_ptrs_off = q_bh_off + offs_q[:, None] * stride_qt + offs_ds[None, :] * stride_qd
        q0 = tl.load(Q0 + q_ptrs_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
        q1 = tl.load(Q1 + q_ptrs_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
        q2 = tl.load(Q2 + q_ptrs_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
        q3 = tl.load(Q3 + q_ptrs_off, mask=q_mask[:, None], other=0.0).to(tl.float32)

        q1_sq = tl.sum(q1 * q1, axis=1)[:, None]
        q2_sq = tl.sum(q2 * q2, axis=1)[:, None]
        q3_sq = tl.sum(q3 * q3, axis=1)[:, None]

        # G0, G1 are [BH, 3] (already broadcast over B for zero-modulo indexing)
        g0_1 = tl.load(G0 + pid_bh * 3 + 0)
        g0_2 = tl.load(G0 + pid_bh * 3 + 1)
        g0_3 = tl.load(G0 + pid_bh * 3 + 2)
        g1_1 = tl.load(G1 + pid_bh * 3 + 0)
        g1_2 = tl.load(G1 + pid_bh * 3 + 1)
        g1_3 = tl.load(G1 + pid_bh * 3 + 2)

        acc_num = tl.zeros((BLOCK_Q, DH), dtype=tl.float32)
        acc_den = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        max_k = tl.minimum((pid_q + 1) * BLOCK_Q, T)
        # Skip only whole tiles preceding the earliest visible key. Maintain
        # the original tile boundaries and reduction order inside the window.
        if READ == "adjacent":
            # Aligned query tiles share the current block and its predecessor.
            start_k = tl.maximum(0, (pid_q * BLOCK_Q // SPAN - 1) * SPAN)
        elif READ == "local":
            first = tl.maximum(0, pid_q * BLOCK_Q + 1 - SPAN)
            start_k = (first // BLOCK_K) * BLOCK_K
        else:
            start_k = 0
        for k_start in range(start_k, max_k, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            k_mask = offs_k < T
            cmask = (offs_q[:, None] >= offs_k[None, :]) & q_mask[:, None] & k_mask[None, :]
            # Inference-only interventions. Leave training and the first SPAN
            # tokens unchanged. Distance zero includes the query's own key.
            if READ == "window" or READ == "local":
                cmask = cmask & (offs_q[:, None] - offs_k[None, :] < SPAN)
            if READ == "first":
                cmask = cmask & ((offs_k[None, :] == 0) | (offs_q[:, None] - offs_k[None, :] < SPAN-1))
            cmask_f = cmask.to(tl.float32)
            if READ == "fade":
                excess = tl.maximum(0, offs_q[:, None] - offs_k[None, :] + 1 - SPAN)
                cmask_f *= tl.exp((-4.0 / SPAN) * excess.to(tl.float32))

            k_ptrs_off = q_bh_off + offs_k[:, None] * stride_qt + offs_ds[None, :] * stride_qd
            k0 = tl.load(K0 + k_ptrs_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
            k1 = tl.load(K1 + k_ptrs_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
            k2 = tl.load(K2 + k_ptrs_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
            k3 = tl.load(K3 + k_ptrs_off, mask=k_mask[:, None], other=0.0).to(tl.float32)

            v_ptrs_off = v_bh_off + offs_k[:, None] * stride_vt + offs_dh[None, :] * stride_vd
            v_blk = tl.load(V + v_ptrs_off, mask=k_mask[:, None], other=0.0).to(tl.float32)

            s0 = _tl_dot(q0, tl.trans(k0), USE_BF16, DOT_PREC) * INV_SQRT_DS
            k0_rate = _tl_binding(s0, FIXED) * cmask_f

            # Stage 1
            dot1 = _tl_dot(q1, tl.trans(k1), USE_BF16, DOT_PREC)
            kp1 = _tl_softplus(dot1 * INV_SQRT_DS) + 1e-4
            k1_sq = tl.sum(k1 * k1, axis=1)[None, :]
            dsq1 = tl.maximum(q1_sq + k1_sq - 2.0 * dot1, 0.0) * INV_DS
            den1 = kp1 + g0_1 + g1_1 * dsq1
            inv1 = 1.0 / den1
            eta1 = kp1 * inv1 if REUSE else kp1 / den1
            S1 = eta1
            if not FIXED:
                L_load = (S1 * inv1 if REUSE else S1 / den1)

            # Stage 2
            dot2 = _tl_dot(q2, tl.trans(k2), USE_BF16, DOT_PREC)
            kp2 = _tl_softplus(dot2 * INV_SQRT_DS) + 1e-4
            k2_sq = tl.sum(k2 * k2, axis=1)[None, :]
            dsq2 = tl.maximum(q2_sq + k2_sq - 2.0 * dot2, 0.0) * INV_DS
            den2 = kp2 + g0_2 + g1_2 * dsq2
            inv2 = 1.0 / den2
            eta2 = kp2 * inv2 if REUSE else kp2 / den2
            S2 = S1 * eta2
            if not FIXED:
                L_load = L_load + (S2 * inv2 if REUSE else S2 / den2)

            # Stage 3
            dot3 = _tl_dot(q3, tl.trans(k3), USE_BF16, DOT_PREC)
            kp3 = _tl_softplus(dot3 * INV_SQRT_DS) + 1e-4
            k3_sq = tl.sum(k3 * k3, axis=1)[None, :]
            dsq3 = tl.maximum(q3_sq + k3_sq - 2.0 * dot3, 0.0) * INV_DS
            den3 = kp3 + g0_3 + g1_3 * dsq3
            inv3 = 1.0 / den3
            eta3 = kp3 * inv3 if REUSE else kp3 / den3
            S3 = S2 * eta3
            if not FIXED:
                L_load = L_load + (S3 * inv3 if REUSE else S3 / den3)

            w = k0_rate * S3
            if FIXED:
                acc_den += tl.sum(w, axis=1)
            else:
                acc_den += tl.sum(k0_rate * L_load, axis=1)
            acc_num += _tl_dot(w, v_blk, USE_BF16, DOT_PREC)

        if FIXED:
            E_free = 1.0 / tl.maximum(acc_den, 1e-30)
        elif READ == "den":
            scale = SPAN / tl.maximum(SPAN, offs_q+1).to(tl.float32)
            E_free = 1.0 / (1.0 + scale * acc_den)
        elif READ == "both":
            # (scale * numerator) / (1 + scale * load)
            inverse = tl.maximum(SPAN, offs_q+1).to(tl.float32) / SPAN
            E_free = 1.0 / (inverse + acc_den)
        else:
            E_free = 1.0 / (1.0 + acc_den)
        out_blk = acc_num * E_free[:, None]

        out_ptrs = OUT + v_bh_off + offs_q[:, None] * stride_vt + offs_dh[None, :] * stride_vd
        tl.store(out_ptrs, out_blk, mask=q_mask[:, None])
        if FIXED:
            # A negative saved reciprocal marks a clamped row (constant denominator).
            E_free = tl.where(acc_den < 1e-30, -E_free, E_free)
        tl.store(EFREE + e_bh_off + offs_q * stride_et, E_free, mask=q_mask)

    @triton.jit
    def _flash_kpa_bwd_dq_kernel(
        Q0, K0, Q1, K1, Q2, K2, Q3, K3, V, DO,
        G0, G1, EFREE, DROW,
        DQ0, DQ1, DQ2, DQ3,
        stride_qh, stride_qt, stride_qd,
        stride_vh, stride_vt, stride_vd,
        stride_eh, stride_et,
        T,
        INV_SQRT_DS: tl.constexpr,
        INV_DS: tl.constexpr,
        DS: tl.constexpr,
        DH: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT_PREC: tl.constexpr,
        USE_BF16: tl.constexpr,
        REUSE: tl.constexpr, FIXED: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_ds = tl.arange(0, DS)
        offs_dh = tl.arange(0, DH)
        q_mask = offs_q < T

        q_bh_off = pid_bh * stride_qh
        v_bh_off = pid_bh * stride_vh
        e_bh_off = pid_bh * stride_eh

        q_off = q_bh_off + offs_q[:, None] * stride_qt + offs_ds[None, :] * stride_qd
        q0 = tl.load(Q0 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
        q1 = tl.load(Q1 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
        q2 = tl.load(Q2 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
        q3 = tl.load(Q3 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
        dO = tl.load(DO + v_bh_off + offs_q[:, None] * stride_vt + offs_dh[None, :] * stride_vd, mask=q_mask[:, None], other=0.0).to(tl.float32)
        E_i = tl.load(EFREE + e_bh_off + offs_q * stride_et, mask=q_mask, other=0.0).to(tl.float32)[:, None]
        D_i = tl.load(DROW + e_bh_off + offs_q * stride_et, mask=q_mask, other=0.0).to(tl.float32)[:, None]
        if FIXED:
            D_i = tl.where(E_i < 0.0, 0.0, D_i)
            E_i = tl.abs(E_i)
        g_den = -E_i * D_i

        q1_sq = tl.sum(q1 * q1, axis=1)[:, None]
        q2_sq = tl.sum(q2 * q2, axis=1)[:, None]
        q3_sq = tl.sum(q3 * q3, axis=1)[:, None]

        g0_1 = tl.load(G0 + pid_bh * 3 + 0)
        g0_2 = tl.load(G0 + pid_bh * 3 + 1)
        g0_3 = tl.load(G0 + pid_bh * 3 + 2)
        g1_1 = tl.load(G1 + pid_bh * 3 + 0)
        g1_2 = tl.load(G1 + pid_bh * 3 + 1)
        g1_3 = tl.load(G1 + pid_bh * 3 + 2)

        dq0_acc = tl.zeros((BLOCK_Q, DS), dtype=tl.float32)
        dq1_acc = tl.zeros((BLOCK_Q, DS), dtype=tl.float32)
        dq2_acc = tl.zeros((BLOCK_Q, DS), dtype=tl.float32)
        dq3_acc = tl.zeros((BLOCK_Q, DS), dtype=tl.float32)

        max_k = tl.minimum((pid_q + 1) * BLOCK_Q, T)
        for k_start in range(0, max_k, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            k_mask = offs_k < T
            cmask = (offs_q[:, None] >= offs_k[None, :]) & q_mask[:, None] & k_mask[None, :]
            cmask_f = cmask.to(tl.float32)

            k_off = q_bh_off + offs_k[:, None] * stride_qt + offs_ds[None, :] * stride_qd
            k0 = tl.load(K0 + k_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
            k1 = tl.load(K1 + k_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
            k2 = tl.load(K2 + k_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
            k3 = tl.load(K3 + k_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
            v_blk = tl.load(V + v_bh_off + offs_k[:, None] * stride_vt + offs_dh[None, :] * stride_vd, mask=k_mask[:, None], other=0.0).to(tl.float32)

            s0 = _tl_dot(q0, tl.trans(k0), USE_BF16, DOT_PREC) * INV_SQRT_DS
            k0_rate = _tl_binding(s0, FIXED) * cmask_f

            # Recompute stages 1..3
            dot1 = _tl_dot(q1, tl.trans(k1), USE_BF16, DOT_PREC)
            kp1 = _tl_softplus(dot1 * INV_SQRT_DS) + 1e-4
            raw1 = q1_sq + tl.sum(k1 * k1, axis=1)[None, :] - 2.0 * dot1
            act1 = (raw1 > 0.0).to(tl.float32)
            koff1 = g0_1 + g1_1 * tl.maximum(raw1, 0.0) * INV_DS
            den1 = kp1 + koff1
            inv1 = 1.0 / den1
            eta1 = kp1 * inv1 if REUSE else kp1 / den1
            S1 = eta1

            dot2 = _tl_dot(q2, tl.trans(k2), USE_BF16, DOT_PREC)
            kp2 = _tl_softplus(dot2 * INV_SQRT_DS) + 1e-4
            raw2 = q2_sq + tl.sum(k2 * k2, axis=1)[None, :] - 2.0 * dot2
            act2 = (raw2 > 0.0).to(tl.float32)
            koff2 = g0_2 + g1_2 * tl.maximum(raw2, 0.0) * INV_DS
            den2 = kp2 + koff2
            inv2 = 1.0 / den2
            eta2 = kp2 * inv2 if REUSE else kp2 / den2
            S2 = S1 * eta2

            dot3 = _tl_dot(q3, tl.trans(k3), USE_BF16, DOT_PREC)
            kp3 = _tl_softplus(dot3 * INV_SQRT_DS) + 1e-4
            raw3 = q3_sq + tl.sum(k3 * k3, axis=1)[None, :] - 2.0 * dot3
            act3 = (raw3 > 0.0).to(tl.float32)
            koff3 = g0_3 + g1_3 * tl.maximum(raw3, 0.0) * INV_DS
            den3 = kp3 + koff3
            inv3 = 1.0 / den3
            eta3 = kp3 * inv3 if REUSE else kp3 / den3
            S3 = S2 * eta3

            dv_score = _tl_dot(dO, tl.trans(v_blk), USE_BF16, DOT_PREC)
            if FIXED:
                # d loss / d weight for row normalization, before external gain.
                g_u = E_i * (dv_score - D_i) * cmask_f
                g_k0 = g_u * S3
            else:
                if REUSE:
                    L_load = S1 * inv1 + S2 * inv2 + S3 * inv3
                else:
                    L_load = S1 / den1 + S2 / den2 + S3 / den3
                g_u = E_i * dv_score * cmask_f
                g_k0 = (g_u * S3 + g_den * L_load) * cmask_f
            g_s0 = g_k0 * _tl_sigmoid(s0) * INV_SQRT_DS
            dq0_acc += _tl_dot(g_s0, k0, USE_BF16, DOT_PREC)

            g_L = 0.0 if FIXED else g_den * k0_rate
            g_S = g_u * k0_rate

            # Backward Stage 3
            g_S3 = g_S + (g_L * inv3 if REUSE else g_L / den3)
            inv_d3_2 = inv3 * inv3 if REUSE else 1.0 / (den3 * den3)
            g_eta3 = g_S3 * S2
            g_kp3 = (g_eta3 * koff3 - g_L * S3) * inv_d3_2
            g_koff3 = -(g_eta3 * kp3 + g_L * S3) * inv_d3_2
            g_dist3 = g_koff3 * g1_3 * act3 * INV_DS
            g_dot3 = g_kp3 * _tl_sigmoid(dot3 * INV_SQRT_DS) * INV_SQRT_DS - 2.0 * g_dist3
            dq3_acc += _tl_dot(g_dot3, k3, USE_BF16, DOT_PREC) + 2.0 * tl.sum(g_dist3, axis=1)[:, None] * q3
            g_S = g_S3 * eta3

            # Backward Stage 2
            g_S2 = g_S + (g_L * inv2 if REUSE else g_L / den2)
            inv_d2_2 = inv2 * inv2 if REUSE else 1.0 / (den2 * den2)
            g_eta2 = g_S2 * S1
            g_kp2 = (g_eta2 * koff2 - g_L * S2) * inv_d2_2
            g_koff2 = -(g_eta2 * kp2 + g_L * S2) * inv_d2_2
            g_dist2 = g_koff2 * g1_2 * act2 * INV_DS
            g_dot2 = g_kp2 * _tl_sigmoid(dot2 * INV_SQRT_DS) * INV_SQRT_DS - 2.0 * g_dist2
            dq2_acc += _tl_dot(g_dot2, k2, USE_BF16, DOT_PREC) + 2.0 * tl.sum(g_dist2, axis=1)[:, None] * q2
            g_S = g_S2 * eta2

            # Backward Stage 1
            g_S1 = g_S + (g_L * inv1 if REUSE else g_L / den1)
            inv_d1_2 = inv1 * inv1 if REUSE else 1.0 / (den1 * den1)
            g_eta1 = g_S1
            g_kp1 = (g_eta1 * koff1 - g_L * S1) * inv_d1_2
            g_koff1 = -(g_eta1 * kp1 + g_L * S1) * inv_d1_2
            g_dist1 = g_koff1 * g1_1 * act1 * INV_DS
            g_dot1 = g_kp1 * _tl_sigmoid(dot1 * INV_SQRT_DS) * INV_SQRT_DS - 2.0 * g_dist1
            dq1_acc += _tl_dot(g_dot1, k1, USE_BF16, DOT_PREC) + 2.0 * tl.sum(g_dist1, axis=1)[:, None] * q1

        tl.store(DQ0 + q_off, dq0_acc, mask=q_mask[:, None])
        tl.store(DQ1 + q_off, dq1_acc, mask=q_mask[:, None])
        tl.store(DQ2 + q_off, dq2_acc, mask=q_mask[:, None])
        tl.store(DQ3 + q_off, dq3_acc, mask=q_mask[:, None])

    @triton.jit
    def _kv_score(q, k, USE_BF16: tl.constexpr, DOT_PREC: tl.constexpr, KEY_MAJOR: tl.constexpr):
        # With K as the row index the score gradients already have the layout
        # needed by dK and dV. Keep Q-major as the default implementation.
        if KEY_MAJOR:
            return _tl_dot(k, tl.trans(q), USE_BF16, DOT_PREC)
        else:
            return _tl_dot(q, tl.trans(k), USE_BF16, DOT_PREC)

    @triton.jit
    def _kv_rows(x, KEY_MAJOR: tl.constexpr):
        if KEY_MAJOR:
            return x
        else:
            return tl.trans(x)

    @triton.jit
    def _gamma_sum(x, KEY_MAJOR: tl.constexpr, PER_KEY: tl.constexpr):
        if PER_KEY:
            return tl.sum(x, axis=1 if KEY_MAJOR else 0)
        else:
            return tl.sum(x)

    @triton.jit
    def _flash_kpa_bwd_dkv_kernel(
        Q0, K0, Q1, K1, Q2, K2, Q3, K3, V, DO,
        G0, G1, EFREE, DROW,
        DK0, DK1, DK2, DK3, DV, DG0_PART, DG1_PART,
        stride_qh, stride_qt, stride_qd,
        stride_vh, stride_vt, stride_vd,
        stride_eh, stride_et,
        T, NUM_K_BLKS,
        INV_SQRT_DS: tl.constexpr,
        INV_DS: tl.constexpr,
        DS: tl.constexpr,
        DH: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT_PREC: tl.constexpr,
        USE_BF16: tl.constexpr,
        REUSE: tl.constexpr, FIXED: tl.constexpr, KEY_MAJOR: tl.constexpr, PER_KEY: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_ds = tl.arange(0, DS)
        offs_dh = tl.arange(0, DH)
        k_mask = offs_k < T

        q_bh_off = pid_bh * stride_qh
        v_bh_off = pid_bh * stride_vh
        e_bh_off = pid_bh * stride_eh

        k_off = q_bh_off + offs_k[:, None] * stride_qt + offs_ds[None, :] * stride_qd
        k0 = tl.load(K0 + k_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
        k1 = tl.load(K1 + k_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
        k2 = tl.load(K2 + k_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
        k3 = tl.load(K3 + k_off, mask=k_mask[:, None], other=0.0).to(tl.float32)
        v_blk = tl.load(V + v_bh_off + offs_k[:, None] * stride_vt + offs_dh[None, :] * stride_vd, mask=k_mask[:, None], other=0.0).to(tl.float32)

        k1_sq = tl.sum(k1 * k1, axis=1)[None, :]
        k2_sq = tl.sum(k2 * k2, axis=1)[None, :]
        k3_sq = tl.sum(k3 * k3, axis=1)[None, :]

        if KEY_MAJOR:
            k1_sq = tl.trans(k1_sq)
            k2_sq = tl.trans(k2_sq)
            k3_sq = tl.trans(k3_sq)

        g0_1 = tl.load(G0 + pid_bh * 3 + 0)
        g0_2 = tl.load(G0 + pid_bh * 3 + 1)
        g0_3 = tl.load(G0 + pid_bh * 3 + 2)
        g1_1 = tl.load(G1 + pid_bh * 3 + 0)
        g1_2 = tl.load(G1 + pid_bh * 3 + 1)
        g1_3 = tl.load(G1 + pid_bh * 3 + 2)

        dk0_acc = tl.zeros((BLOCK_K, DS), dtype=tl.float32)
        dk1_acc = tl.zeros((BLOCK_K, DS), dtype=tl.float32)
        dk2_acc = tl.zeros((BLOCK_K, DS), dtype=tl.float32)
        dk3_acc = tl.zeros((BLOCK_K, DS), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_K, DH), dtype=tl.float32)

        # Delay six cross-warp reductions until all Q tiles have been read.
        if PER_KEY:
            empty = tl.zeros((BLOCK_K,), dtype=tl.float32)
        else:
            empty = 0.0
        dg0_1_acc, dg0_2_acc, dg0_3_acc = empty, empty, empty
        dg1_1_acc, dg1_2_acc, dg1_3_acc = empty, empty, empty

        q_start0 = (pid_k * BLOCK_K // BLOCK_Q) * BLOCK_Q
        for q_start in range(q_start0, T, BLOCK_Q):
            offs_q = q_start + tl.arange(0, BLOCK_Q)
            q_mask = offs_q < T
            cmask = (offs_q[:, None] >= offs_k[None, :]) & q_mask[:, None] & k_mask[None, :]
            cmask_f = cmask.to(tl.float32)

            q_off = q_bh_off + offs_q[:, None] * stride_qt + offs_ds[None, :] * stride_qd
            q0 = tl.load(Q0 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
            q1 = tl.load(Q1 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
            q2 = tl.load(Q2 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
            q3 = tl.load(Q3 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
            dO = tl.load(DO + v_bh_off + offs_q[:, None] * stride_vt + offs_dh[None, :] * stride_vd, mask=q_mask[:, None], other=0.0).to(tl.float32)
            E_i = tl.load(EFREE + e_bh_off + offs_q * stride_et, mask=q_mask, other=0.0).to(tl.float32)[:, None]
            D_i = tl.load(DROW + e_bh_off + offs_q * stride_et, mask=q_mask, other=0.0).to(tl.float32)[:, None]
            if KEY_MAJOR:
                E_i = tl.trans(E_i)
                D_i = tl.trans(D_i)
                cmask_f = tl.trans(cmask_f)
            if FIXED:
                D_i = tl.where(E_i < 0.0, 0.0, D_i)
                E_i = tl.abs(E_i)
            g_den = -E_i * D_i

            s0 = _kv_score(q0, k0, USE_BF16, DOT_PREC, KEY_MAJOR) * INV_SQRT_DS
            k0_rate = _tl_binding(s0, FIXED) * cmask_f

            dot1 = _kv_score(q1, k1, USE_BF16, DOT_PREC, KEY_MAJOR)
            kp1 = _tl_softplus(dot1 * INV_SQRT_DS) + 1e-4
            raw1 = _kv_rows(tl.sum(q1 * q1, axis=1)[None, :], KEY_MAJOR) + k1_sq - 2.0 * dot1
            act1 = (raw1 > 0.0).to(tl.float32)
            dsq1 = tl.maximum(raw1, 0.0) * INV_DS
            koff1 = g0_1 + g1_1 * dsq1
            den1 = kp1 + koff1
            inv1 = 1.0 / den1
            eta1 = kp1 * inv1 if REUSE else kp1 / den1
            S1 = eta1

            dot2 = _kv_score(q2, k2, USE_BF16, DOT_PREC, KEY_MAJOR)
            kp2 = _tl_softplus(dot2 * INV_SQRT_DS) + 1e-4
            raw2 = _kv_rows(tl.sum(q2 * q2, axis=1)[None, :], KEY_MAJOR) + k2_sq - 2.0 * dot2
            act2 = (raw2 > 0.0).to(tl.float32)
            dsq2 = tl.maximum(raw2, 0.0) * INV_DS
            koff2 = g0_2 + g1_2 * dsq2
            den2 = kp2 + koff2
            inv2 = 1.0 / den2
            eta2 = kp2 * inv2 if REUSE else kp2 / den2
            S2 = S1 * eta2

            dot3 = _kv_score(q3, k3, USE_BF16, DOT_PREC, KEY_MAJOR)
            kp3 = _tl_softplus(dot3 * INV_SQRT_DS) + 1e-4
            raw3 = _kv_rows(tl.sum(q3 * q3, axis=1)[None, :], KEY_MAJOR) + k3_sq - 2.0 * dot3
            act3 = (raw3 > 0.0).to(tl.float32)
            dsq3 = tl.maximum(raw3, 0.0) * INV_DS
            koff3 = g0_3 + g1_3 * dsq3
            den3 = kp3 + koff3
            inv3 = 1.0 / den3
            eta3 = kp3 * inv3 if REUSE else kp3 / den3
            S3 = S2 * eta3

            phi = E_i * k0_rate * S3
            dv_acc += _tl_dot(_kv_rows(phi, KEY_MAJOR), dO, USE_BF16, DOT_PREC)

            dv_score = _kv_score(dO, v_blk, USE_BF16, DOT_PREC, KEY_MAJOR)
            if FIXED:
                # d loss / d weight for row normalization, before external gain.
                g_u = E_i * (dv_score - D_i) * cmask_f
                g_k0 = g_u * S3
            else:
                if REUSE:
                    L_load = S1 * inv1 + S2 * inv2 + S3 * inv3
                else:
                    L_load = S1 / den1 + S2 / den2 + S3 / den3
                g_u = E_i * dv_score * cmask_f
                g_k0 = (g_u * S3 + g_den * L_load) * cmask_f
            g_s0 = g_k0 * _tl_sigmoid(s0) * INV_SQRT_DS
            dk0_acc += _tl_dot(_kv_rows(g_s0, KEY_MAJOR), q0, USE_BF16, DOT_PREC)

            g_L = 0.0 if FIXED else g_den * k0_rate
            g_S = g_u * k0_rate

            # Stage 3
            g_S3 = g_S + (g_L * inv3 if REUSE else g_L / den3)
            inv_d3_2 = inv3 * inv3 if REUSE else 1.0 / (den3 * den3)
            g_eta3 = g_S3 * S2
            g_kp3 = (g_eta3 * koff3 - g_L * S3) * inv_d3_2
            g_koff3 = -(g_eta3 * kp3 + g_L * S3) * inv_d3_2
            dg0_3_acc += _gamma_sum(g_koff3, KEY_MAJOR, PER_KEY)
            dg1_3_acc += _gamma_sum(g_koff3 * dsq3, KEY_MAJOR, PER_KEY)
            if PER_KEY:
                g_dist3 = g_koff3 * (g1_3 * INV_DS) * act3
            else:
                g_dist3 = g_koff3 * g1_3 * act3 * INV_DS
            g_dot3 = g_kp3 * _tl_sigmoid(dot3 * INV_SQRT_DS) * INV_SQRT_DS - 2.0 * g_dist3
            dk3_acc += _tl_dot(_kv_rows(g_dot3, KEY_MAJOR), q3, USE_BF16, DOT_PREC) + 2.0 * tl.sum(g_dist3, axis=1 if KEY_MAJOR else 0)[:, None] * k3
            g_S = g_S3 * eta3

            # Stage 2
            g_S2 = g_S + (g_L * inv2 if REUSE else g_L / den2)
            inv_d2_2 = inv2 * inv2 if REUSE else 1.0 / (den2 * den2)
            g_eta2 = g_S2 * S1
            g_kp2 = (g_eta2 * koff2 - g_L * S2) * inv_d2_2
            g_koff2 = -(g_eta2 * kp2 + g_L * S2) * inv_d2_2
            dg0_2_acc += _gamma_sum(g_koff2, KEY_MAJOR, PER_KEY)
            dg1_2_acc += _gamma_sum(g_koff2 * dsq2, KEY_MAJOR, PER_KEY)
            if PER_KEY:
                g_dist2 = g_koff2 * (g1_2 * INV_DS) * act2
            else:
                g_dist2 = g_koff2 * g1_2 * act2 * INV_DS
            g_dot2 = g_kp2 * _tl_sigmoid(dot2 * INV_SQRT_DS) * INV_SQRT_DS - 2.0 * g_dist2
            dk2_acc += _tl_dot(_kv_rows(g_dot2, KEY_MAJOR), q2, USE_BF16, DOT_PREC) + 2.0 * tl.sum(g_dist2, axis=1 if KEY_MAJOR else 0)[:, None] * k2
            g_S = g_S2 * eta2

            # Stage 1
            g_S1 = g_S + (g_L * inv1 if REUSE else g_L / den1)
            inv_d1_2 = inv1 * inv1 if REUSE else 1.0 / (den1 * den1)
            g_eta1 = g_S1
            g_kp1 = (g_eta1 * koff1 - g_L * S1) * inv_d1_2
            g_koff1 = -(g_eta1 * kp1 + g_L * S1) * inv_d1_2
            dg0_1_acc += _gamma_sum(g_koff1, KEY_MAJOR, PER_KEY)
            dg1_1_acc += _gamma_sum(g_koff1 * dsq1, KEY_MAJOR, PER_KEY)
            if PER_KEY:
                g_dist1 = g_koff1 * (g1_1 * INV_DS) * act1
            else:
                g_dist1 = g_koff1 * g1_1 * act1 * INV_DS
            g_dot1 = g_kp1 * _tl_sigmoid(dot1 * INV_SQRT_DS) * INV_SQRT_DS - 2.0 * g_dist1
            dk1_acc += _tl_dot(_kv_rows(g_dot1, KEY_MAJOR), q1, USE_BF16, DOT_PREC) + 2.0 * tl.sum(g_dist1, axis=1 if KEY_MAJOR else 0)[:, None] * k1

        tl.store(DK0 + k_off, dk0_acc, mask=k_mask[:, None])
        tl.store(DK1 + k_off, dk1_acc, mask=k_mask[:, None])
        tl.store(DK2 + k_off, dk2_acc, mask=k_mask[:, None])
        tl.store(DK3 + k_off, dk3_acc, mask=k_mask[:, None])
        tl.store(DV + v_bh_off + offs_k[:, None] * stride_vt + offs_dh[None, :] * stride_vd, dv_acc, mask=k_mask[:, None])

        if PER_KEY:
            dg0_1_acc = tl.sum(dg0_1_acc, axis=0)
            dg0_2_acc = tl.sum(dg0_2_acc, axis=0)
            dg0_3_acc = tl.sum(dg0_3_acc, axis=0)
            dg1_1_acc = tl.sum(dg1_1_acc, axis=0)
            dg1_2_acc = tl.sum(dg1_2_acc, axis=0)
            dg1_3_acc = tl.sum(dg1_3_acc, axis=0)
        part_off = (pid_bh * NUM_K_BLKS + pid_k) * 3
        tl.store(DG0_PART + part_off + 0, dg0_1_acc)
        tl.store(DG0_PART + part_off + 1, dg0_2_acc)
        tl.store(DG0_PART + part_off + 2, dg0_3_acc)
        tl.store(DG1_PART + part_off + 0, dg1_1_acc)
        tl.store(DG1_PART + part_off + 1, dg1_2_acc)
        tl.store(DG1_PART + part_off + 2, dg1_3_acc)


class _FlashKPAFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q0, k0, v, gamma0, gamma1, dot_prec, variant, tiles, launch, read, span, *stages):
        B, H, T, width = q0.shape
        Dh = v.shape[-1]
        BH = B * H
        direct = not stages
        Ds = width // 4 if direct else width
        if direct:
            # Keep all four stages in one row. The Triton kernels accept
            # strides in elements and upcast the raw activations on load.
            q0c, q1c, q2c, q3c = q0.contiguous().view(BH, T, width).split(Ds, -1)
            k0c, k1c, k2c, k3c = k0.contiguous().view(BH, T, width).split(Ds, -1)
        else:
            q0c, k0c = q0.reshape(BH, T, Ds).contiguous(), k0.reshape(BH, T, Ds).contiguous()
            if variant == "legacy":
                q1c, k1c, q2c, k2c, q3c, k3c = (
                    x.reshape(BH, T, Ds).contiguous() for x in stages)
            else:
                # Pack once per projection. Avoid six separate select-backward
                # scatters into full [B,H,3,T,D] tensors in the autograd graph.
                qm, km = (x.permute(2, 0, 1, 3, 4).contiguous().view(3, BH, T, Ds)
                          for x in stages)
                q1c, q2c, q3c = qm.unbind()
                k1c, k2c, k3c = km.unbind()
        vc = v.reshape(BH, T, Dh).contiguous()

        g0_bh = gamma0.view(1, H, 3).expand(B, H, 3).reshape(BH, 3).contiguous()
        g1_bh = gamma1.view(1, H, 3).expand(B, H, 3).reshape(BH, 3).contiguous()

        out = torch.empty_like(vc, dtype=torch.float32)
        efree = torch.empty((BH, T), device=q0.device, dtype=torch.float32)

        BLOCK_Q, BLOCK_K = tiles[:2]
        use_bf16 = (dot_prec == "bf16")
        triton_prec = "tf32" if use_bf16 else dot_prec
        grid = (triton.cdiv(T, BLOCK_Q), BH)
        _flash_kpa_fwd_kernel[grid](
            q0c, k0c, q1c, k1c, q2c, k2c, q3c, k3c, vc,
            g0_bh, g1_bh, out, efree,
            0, q0c.stride(0), q0c.stride(1), q0c.stride(2),
            0, vc.stride(0), vc.stride(1), vc.stride(2),
            0, efree.stride(0), efree.stride(1),
            T,
            INV_SQRT_DS=1.0 / math.sqrt(Ds),
            INV_DS=1.0 / float(Ds),
            DS=Ds, DH=Dh,
            BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K,
            DOT_PREC=triton_prec,
            USE_BF16=use_bf16,
            REUSE=variant not in ("legacy", "packed"), FIXED=variant == "fixed",
            READ=read, SPAN=span,
            num_warps=launch[0], num_stages=launch[1],
        )
        ctx.save_for_backward(q0c, k0c, q1c, k1c, q2c, k2c, q3c, k3c, vc, g0_bh, g1_bh, out, efree)
        ctx.meta = (B, H, T, Ds, Dh, dot_prec, variant, tiles, launch, direct)
        ctx.block_span = span if read == "adjacent" else 0
        return out.view(B, H, T, Dh)

    @staticmethod
    def backward(ctx, dO):
        q0c, k0c, q1c, k1c, q2c, k2c, q3c, k3c, vc, g0_bh, g1_bh, out, efree = ctx.saved_tensors
        B, H, T, Ds, Dh, dot_prec, variant, tiles, launch, direct = ctx.meta
        BH = B * H
        dOc = dO.reshape(BH, T, Dh).float().contiguous()
        drow = (dOc * out).sum(dim=-1).contiguous()

        if direct:
            dq = q0c.new_empty((BH, T, 4*Ds))
            dk = k0c.new_empty((BH, T, 4*Ds))
            dq0, dq1, dq2, dq3 = dq.split(Ds, -1)
            dk0, dk1, dk2, dk3 = dk.split(Ds, -1)
        else:
            dq0, dk0 = torch.empty_like(q0c), torch.empty_like(k0c)
            dqm = q0c.new_empty((3, BH, T, Ds))
            dkm = k0c.new_empty((3, BH, T, Ds))
            dq1, dq2, dq3 = dqm.unbind()
            dk1, dk2, dk3 = dkm.unbind()
        dv = torch.empty_like(vc)

        BLOCK_Q, BLOCK_K = tiles[2:4]
        kv_q, kv_k = tiles[-2:]
        use_bf16 = (dot_prec == "bf16")
        triton_prec = "tf32" if use_bf16 else dot_prec
        num_k_blks = triton.cdiv(T, kv_k)
        dg0_part = torch.empty((BH, num_k_blks, 3), device=q0c.device, dtype=torch.float32)
        dg1_part = torch.empty((BH, num_k_blks, 3), device=q0c.device, dtype=torch.float32)

        _flash_kpa_bwd_dq_kernel[(triton.cdiv(T, BLOCK_Q), BH)](
            q0c, k0c, q1c, k1c, q2c, k2c, q3c, k3c, vc, dOc,
            g0_bh, g1_bh, efree, drow,
            dq0, dq1, dq2, dq3,
            q0c.stride(0), q0c.stride(1), q0c.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            efree.stride(0), efree.stride(1),
            T,
            INV_SQRT_DS=1.0 / math.sqrt(Ds),
            INV_DS=1.0 / float(Ds),
            DS=Ds, DH=Dh,
            BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K,
            DOT_PREC=triton_prec,
            USE_BF16=use_bf16,
            REUSE=variant not in ("legacy", "packed"), FIXED=variant == "fixed",
            num_warps=launch[2], num_stages=launch[3],
        )

        _flash_kpa_bwd_dkv_kernel[(num_k_blks, BH)](
            q0c, k0c, q1c, k1c, q2c, k2c, q3c, k3c, vc, dOc,
            g0_bh, g1_bh, efree, drow,
            dk0, dk1, dk2, dk3, dv, dg0_part, dg1_part,
            q0c.stride(0), q0c.stride(1), q0c.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            efree.stride(0), efree.stride(1),
            T, num_k_blks,
            INV_SQRT_DS=1.0 / math.sqrt(Ds),
            INV_DS=1.0 / float(Ds),
            DS=Ds, DH=Dh,
            BLOCK_Q=kv_q, BLOCK_K=kv_k,
            DOT_PREC=triton_prec,
            USE_BF16=use_bf16,
            REUSE=variant not in ("legacy", "packed"), FIXED=variant == "fixed",
            KEY_MAJOR=variant in ("key_major", "key_reduce"),
            PER_KEY=variant in ("reduce", "key_reduce"),
            num_warps=launch[-2], num_stages=launch[-1],
        )

        dg0 = dg0_part.view(B, H, num_k_blks, 3).sum(dim=(0, 2)).view(1, H, 3, 1, 1)
        dg1 = dg1_part.view(B, H, num_k_blks, 3).sum(dim=(0, 2)).view(1, H, 3, 1, 1)
        if direct:
            return (dq.view(B, H, T, 4*Ds), dk.view(B, H, T, 4*Ds),
                    dv.view(B, H, T, Dh), dg0, dg1, None, None, None, None, None, None)
        common = (dq0.view(B, H, T, Ds), dk0.view(B, H, T, Ds),
                  dv.view(B, H, T, Dh), dg0, dg1, None, None, None, None, None, None)
        if variant == "legacy":
            return common + tuple(x.view(B, H, T, Ds) for x in (dq1, dk1, dq2, dk2, dq3, dk3))
        return common + tuple(x.view(3, B, H, T, Ds).permute(1, 2, 0, 3, 4) for x in (dqm, dkm))


DEFAULT_TILES = (64, 64, 64, 32)
DEFAULT_LAUNCH = (4, 2, 4, 2)


def _check_options(variant, tiles, launch, dot_prec, read, span):
    if read not in ("plain", "window", "local", "first", "fade", "den", "both") or not isinstance(span, int) or span < 2:
        raise ValueError((read, span))
    if read != "plain" and (torch.is_grad_enabled() or variant == "fixed"):
        raise ValueError("Read interventions require no_grad and dynamic KPA")
    if variant not in ("legacy", "packed", "reuse", "fixed", "key_major", "reduce", "key_reduce"):
        raise ValueError(variant)
    if len(tiles) not in (4, 6) or any(n not in (16, 32, 64, 128) for n in tiles):
        raise ValueError(tiles)
    if (len(launch) not in (4, 6) or any(n not in (2, 4, 8) for n in launch[::2])
            or any(n not in (1, 2, 3) for n in launch[1::2])):
        raise ValueError(launch)
    if dot_prec not in ("ieee", "tf32", "bf16"):
        raise ValueError(dot_prec)


def flash_kpa_heads(q, k, v, gamma0, gamma1, dot_prec="tf32", *, variant="reuse",
                    tiles=DEFAULT_TILES, launch=DEFAULT_LAUNCH, read="plain", span=512, joint=False):
    """Read Q/K/V as full heads, retaining BF16 storage when supplied.

    The score, distance and reduction math is the same as in flash_kpa_triton.
    Return FP32 outputs. Gradients use their respective inputs' storage dtypes.
    With joint=True, read="adjacent" restricts training to the current
    causal block of size span and the previous whole block.
    """
    adjacent = read == "adjacent"
    _check_options(variant, tiles, launch, dot_prec, "plain" if adjacent else read, span)
    if adjacent and (not joint or any(span % n for n in (*tiles[:2], *tiles[-2:]))):
        raise ValueError("adjacent requires joint backward and tile-aligned blocks")
    b, h, t, width = q.shape
    if (width != 64 or k.shape != q.shape or v.shape != q.shape or min(b, h, t) <= 0
            or gamma0.shape != (1, h, 3, 1, 1) or gamma1.shape != gamma0.shape):
        raise ValueError("Expected complete 64-wide heads and one rate per head/stage")
    if (q.dtype not in (torch.bfloat16, torch.float32) or k.dtype != q.dtype or v.dtype != q.dtype
            or gamma0.dtype != torch.float32 or gamma1.dtype != torch.float32
            or any(x.device != q.device for x in (k, v, gamma0, gamma1))):
        raise ValueError("Expected colocated FP32 or BF16 heads and FP32 rates")
    function = _FlashKPAFunction
    if joint:
        if variant not in ("reuse", "reduce"):
            raise ValueError("Joint gradients require reuse or reduce")
        from lab.flash_kpa_joint import _FlashKPAJointFunction
        function = _FlashKPAJointFunction
    return function.apply(q, k, v, gamma0, gamma1, dot_prec, variant,
                          tuple(tiles), tuple(launch), read, span)


def flash_kpa_triton(q0, k0, qm, km, v, gamma0, gamma1, dot_prec="tf32", *,
                     variant="legacy", tiles=DEFAULT_TILES, launch=DEFAULT_LAUNCH,
                     read="plain", span=512):
    """The fixed variant returns the normalized read. Apply its positional gain outside.

    Tile and launch pairs specify forward, dQ and optionally dKV. Omitting the final
    pair reuses the dQ shape. key_major changes the internal dKV layout.
    reduce accumulates gamma gradients per key. key_reduce combines both.
    Non-plain reads change only the forward kernel and require no_grad.
    """
    _check_options(variant, tiles, launch, dot_prec, read, span)
    b, h, t, ds = q0.shape
    if (ds != 16 or k0.shape != q0.shape or qm.shape != (b, h, 3, t, ds)
            or km.shape != qm.shape or v.shape != (b, h, t, 64)
            or gamma0.shape != (1, h, 3, 1, 1) or gamma1.shape != gamma0.shape
            or min(b, h, t) <= 0):
        raise ValueError("Expected M=3, Ds=16, Dh=64 and one rate per head/stage")
    if any(x.device != q0.device or x.dtype != torch.float32
           for x in (q0, k0, qm, km, v, gamma0, gamma1)):
        raise ValueError("Flash-KPA requires colocated FP32 inputs")
    stages = (qm, km)
    if variant == "legacy":
        stages = tuple(z[:, :, i] for i in range(3) for z in (qm, km))
    return _FlashKPAFunction.apply(q0, k0, v, gamma0, gamma1, dot_prec, variant, tuple(tiles), tuple(launch), read, span, *stages)
