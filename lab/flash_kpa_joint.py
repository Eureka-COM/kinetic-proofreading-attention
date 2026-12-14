"""Research prototype: Flash-KPA dynamic backward with dQ and dKV in one pass.

The existing ``variant='reuse'`` backward recomputes every causal score tile
twice: once in the dQ kernel (Q-major loop) and once in the dKV kernel
(K-major loop). This module keeps the dKV loop (outer K tile, inner Q tiles)
and scatters the dQ contribution of each (Q, K) tile with FP32 ``atomic_add``.
The math is the exact closed form of ``lab.flash_kpa``; dQ atomic order is not
deterministic. The head API also allows per-key rate reductions and BF16 dots.

Forward is the unchanged ``reuse`` forward kernel. Tile and launch pairs are
(forward, joint backward); a 6-tuple ignores the middle (dQ) pair, so
``tiles=(32, 32, 32, 16)`` uses BLOCK_Q=32, BLOCK_K=16 for the joint kernel,
matching the dKV shape that ``flash_kpa_triton`` would use.
"""
import math

import torch

from lab.flash_kpa import (HAS_TRITON, _FlashKPAFunction, _check_options)

if HAS_TRITON:
    import triton
    import triton.language as tl
    from lab.flash_kpa import _gamma_sum, _tl_dot, _tl_sigmoid, _tl_softplus

    @triton.jit
    def _flash_kpa_bwd_joint_kernel(
        Q0, K0, Q1, K1, Q2, K2, Q3, K3, V, DO,
        G0, G1, EFREE, DROW,
        DQ0, DQ1, DQ2, DQ3,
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
        PER_KEY: tl.constexpr,
        BLOCK_SPAN: tl.constexpr,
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
        v_blk = tl.load(V + v_bh_off + offs_k[:, None] * stride_vt + offs_dh[None, :] * stride_vd,
                        mask=k_mask[:, None], other=0.0).to(tl.float32)

        k1_sq = tl.sum(k1 * k1, axis=1)[None, :]
        k2_sq = tl.sum(k2 * k2, axis=1)[None, :]
        k3_sq = tl.sum(k3 * k3, axis=1)[None, :]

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
        dg0_1_acc = tl.zeros((BLOCK_K,), tl.float32) if PER_KEY else 0.0
        dg0_2_acc = tl.zeros((BLOCK_K,), tl.float32) if PER_KEY else 0.0
        dg0_3_acc = tl.zeros((BLOCK_K,), tl.float32) if PER_KEY else 0.0
        dg1_1_acc = tl.zeros((BLOCK_K,), tl.float32) if PER_KEY else 0.0
        dg1_2_acc = tl.zeros((BLOCK_K,), tl.float32) if PER_KEY else 0.0
        dg1_3_acc = tl.zeros((BLOCK_K,), tl.float32) if PER_KEY else 0.0

        q_start0 = (pid_k * BLOCK_K // BLOCK_Q) * BLOCK_Q
        # Each key contributes to its own block and the next one only.
        if BLOCK_SPAN:
            q_stop = tl.minimum(T, (pid_k * BLOCK_K // BLOCK_SPAN + 2) * BLOCK_SPAN)
        else:
            q_stop = T
        for q_start in range(q_start0, q_stop, BLOCK_Q):
            offs_q = q_start + tl.arange(0, BLOCK_Q)
            q_mask = offs_q < T
            cmask = (offs_q[:, None] >= offs_k[None, :]) & q_mask[:, None] & k_mask[None, :]
            cmask_f = cmask.to(tl.float32)

            q_off = q_bh_off + offs_q[:, None] * stride_qt + offs_ds[None, :] * stride_qd
            q0 = tl.load(Q0 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
            q1 = tl.load(Q1 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
            q2 = tl.load(Q2 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
            q3 = tl.load(Q3 + q_off, mask=q_mask[:, None], other=0.0).to(tl.float32)
            dO = tl.load(DO + v_bh_off + offs_q[:, None] * stride_vt + offs_dh[None, :] * stride_vd,
                         mask=q_mask[:, None], other=0.0).to(tl.float32)
            E_i = tl.load(EFREE + e_bh_off + offs_q * stride_et, mask=q_mask, other=0.0).to(tl.float32)[:, None]
            D_i = tl.load(DROW + e_bh_off + offs_q * stride_et, mask=q_mask, other=0.0).to(tl.float32)[:, None]
            g_den = -E_i * D_i

            s0 = _tl_dot(q0, tl.trans(k0), USE_BF16, DOT_PREC) * INV_SQRT_DS
            k0_rate = _tl_softplus(s0) * cmask_f

            dot1 = _tl_dot(q1, tl.trans(k1), USE_BF16, DOT_PREC)
            kp1 = _tl_softplus(dot1 * INV_SQRT_DS) + 1e-4
            raw1 = tl.sum(q1 * q1, axis=1)[:, None] + k1_sq - 2.0 * dot1
            act1 = (raw1 > 0.0).to(tl.float32)
            dsq1 = tl.maximum(raw1, 0.0) * INV_DS
            koff1 = g0_1 + g1_1 * dsq1
            inv1 = 1.0 / (kp1 + koff1)
            eta1 = kp1 * inv1
            S1 = eta1

            dot2 = _tl_dot(q2, tl.trans(k2), USE_BF16, DOT_PREC)
            kp2 = _tl_softplus(dot2 * INV_SQRT_DS) + 1e-4
            raw2 = tl.sum(q2 * q2, axis=1)[:, None] + k2_sq - 2.0 * dot2
            act2 = (raw2 > 0.0).to(tl.float32)
            dsq2 = tl.maximum(raw2, 0.0) * INV_DS
            koff2 = g0_2 + g1_2 * dsq2
            inv2 = 1.0 / (kp2 + koff2)
            eta2 = kp2 * inv2
            S2 = S1 * eta2

            dot3 = _tl_dot(q3, tl.trans(k3), USE_BF16, DOT_PREC)
            kp3 = _tl_softplus(dot3 * INV_SQRT_DS) + 1e-4
            raw3 = tl.sum(q3 * q3, axis=1)[:, None] + k3_sq - 2.0 * dot3
            act3 = (raw3 > 0.0).to(tl.float32)
            dsq3 = tl.maximum(raw3, 0.0) * INV_DS
            koff3 = g0_3 + g1_3 * dsq3
            inv3 = 1.0 / (kp3 + koff3)
            eta3 = kp3 * inv3
            S3 = S2 * eta3

            phi = E_i * k0_rate * S3
            dv_acc += _tl_dot(tl.trans(phi), dO, USE_BF16, DOT_PREC)

            dv_score = _tl_dot(dO, tl.trans(v_blk), USE_BF16, DOT_PREC)
            L_load = S1 * inv1 + S2 * inv2 + S3 * inv3
            g_u = E_i * dv_score * cmask_f
            g_k0 = (g_u * S3 + g_den * L_load) * cmask_f
            g_s0 = g_k0 * _tl_sigmoid(s0) * INV_SQRT_DS
            dk0_acc += _tl_dot(tl.trans(g_s0), q0, USE_BF16, DOT_PREC)
            dq_mask = q_mask[:, None]
            tl.atomic_add(DQ0 + q_off, _tl_dot(g_s0, k0, USE_BF16, DOT_PREC), mask=dq_mask, sem="relaxed")

            g_L = g_den * k0_rate
            g_S = g_u * k0_rate

            # Stage 3
            g_S3 = g_S + g_L * inv3
            inv_d3_2 = inv3 * inv3
            g_eta3 = g_S3 * S2
            g_kp3 = (g_eta3 * koff3 - g_L * S3) * inv_d3_2
            g_koff3 = -(g_eta3 * kp3 + g_L * S3) * inv_d3_2
            dg0_3_acc += _gamma_sum(g_koff3, False, PER_KEY)
            dg1_3_acc += _gamma_sum(g_koff3 * dsq3, False, PER_KEY)
            g_dist3 = g_koff3 * g1_3 * act3 * INV_DS
            g_dot3 = g_kp3 * _tl_sigmoid(dot3 * INV_SQRT_DS) * INV_SQRT_DS - 2.0 * g_dist3
            dk3_acc += _tl_dot(tl.trans(g_dot3), q3, USE_BF16, DOT_PREC) + 2.0 * tl.sum(g_dist3, axis=0)[:, None] * k3
            tl.atomic_add(DQ3 + q_off, _tl_dot(g_dot3, k3, USE_BF16, DOT_PREC)
                          + 2.0 * tl.sum(g_dist3, axis=1)[:, None] * q3, mask=dq_mask, sem="relaxed")
            g_S = g_S3 * eta3

            # Stage 2
            g_S2 = g_S + g_L * inv2
            inv_d2_2 = inv2 * inv2
            g_eta2 = g_S2 * S1
            g_kp2 = (g_eta2 * koff2 - g_L * S2) * inv_d2_2
            g_koff2 = -(g_eta2 * kp2 + g_L * S2) * inv_d2_2
            dg0_2_acc += _gamma_sum(g_koff2, False, PER_KEY)
            dg1_2_acc += _gamma_sum(g_koff2 * dsq2, False, PER_KEY)
            g_dist2 = g_koff2 * g1_2 * act2 * INV_DS
            g_dot2 = g_kp2 * _tl_sigmoid(dot2 * INV_SQRT_DS) * INV_SQRT_DS - 2.0 * g_dist2
            dk2_acc += _tl_dot(tl.trans(g_dot2), q2, USE_BF16, DOT_PREC) + 2.0 * tl.sum(g_dist2, axis=0)[:, None] * k2
            tl.atomic_add(DQ2 + q_off, _tl_dot(g_dot2, k2, USE_BF16, DOT_PREC)
                          + 2.0 * tl.sum(g_dist2, axis=1)[:, None] * q2, mask=dq_mask, sem="relaxed")
            g_S = g_S2 * eta2

            # Stage 1
            g_S1 = g_S + g_L * inv1
            inv_d1_2 = inv1 * inv1
            g_kp1 = (g_S1 * koff1 - g_L * S1) * inv_d1_2
            g_koff1 = -(g_S1 * kp1 + g_L * S1) * inv_d1_2
            dg0_1_acc += _gamma_sum(g_koff1, False, PER_KEY)
            dg1_1_acc += _gamma_sum(g_koff1 * dsq1, False, PER_KEY)
            g_dist1 = g_koff1 * g1_1 * act1 * INV_DS
            g_dot1 = g_kp1 * _tl_sigmoid(dot1 * INV_SQRT_DS) * INV_SQRT_DS - 2.0 * g_dist1
            dk1_acc += _tl_dot(tl.trans(g_dot1), q1, USE_BF16, DOT_PREC) + 2.0 * tl.sum(g_dist1, axis=0)[:, None] * k1
            tl.atomic_add(DQ1 + q_off, _tl_dot(g_dot1, k1, USE_BF16, DOT_PREC)
                          + 2.0 * tl.sum(g_dist1, axis=1)[:, None] * q1, mask=dq_mask, sem="relaxed")

        tl.store(DK0 + k_off, dk0_acc, mask=k_mask[:, None])
        tl.store(DK1 + k_off, dk1_acc, mask=k_mask[:, None])
        tl.store(DK2 + k_off, dk2_acc, mask=k_mask[:, None])
        tl.store(DK3 + k_off, dk3_acc, mask=k_mask[:, None])
        tl.store(DV + v_bh_off + offs_k[:, None] * stride_vt + offs_dh[None, :] * stride_vd,
                 dv_acc, mask=k_mask[:, None])
        if PER_KEY:
            dg0_1_acc = tl.sum(dg0_1_acc, axis=0)
            dg1_1_acc = tl.sum(dg1_1_acc, axis=0)
            dg0_2_acc = tl.sum(dg0_2_acc, axis=0)
            dg1_2_acc = tl.sum(dg1_2_acc, axis=0)
            dg0_3_acc = tl.sum(dg0_3_acc, axis=0)
            dg1_3_acc = tl.sum(dg1_3_acc, axis=0)
        part_off = (pid_bh * NUM_K_BLKS + pid_k) * 3
        tl.store(DG0_PART + part_off + 0, dg0_1_acc)
        tl.store(DG0_PART + part_off + 1, dg0_2_acc)
        tl.store(DG0_PART + part_off + 2, dg0_3_acc)
        tl.store(DG1_PART + part_off + 0, dg1_1_acc)
        tl.store(DG1_PART + part_off + 1, dg1_2_acc)
        tl.store(DG1_PART + part_off + 2, dg1_3_acc)


class _FlashKPAJointFunction(_FlashKPAFunction):
    """Same forward as variant='reuse'; one joint backward kernel."""

    @staticmethod
    def backward(ctx, dO):
        q0c, k0c, q1c, k1c, q2c, k2c, q3c, k3c, vc, g0_bh, g1_bh, out, efree = ctx.saved_tensors
        B, H, T, Ds, Dh, dot_prec, variant, tiles, launch, direct = ctx.meta
        BH = B * H
        dOc = dO.reshape(BH, T, Dh).float().contiguous()
        drow = (dOc * out).sum(dim=-1).contiguous()

        # dQ is accumulated with atomics and therefore needs zeroed storage.
        if direct:
            # Atomic addition always uses FP32 even for BF16 head storage.
            dq = q0c.new_zeros((BH, T, 4*Ds), dtype=torch.float32)
            dk = k0c.new_empty((BH, T, 4*Ds))
            dq0, dq1, dq2, dq3 = dq.split(Ds, -1)
            dk0, dk1, dk2, dk3 = dk.split(Ds, -1)
        else:
            dq0 = torch.zeros_like(q0c)
            dqm = q0c.new_zeros((3, BH, T, Ds))
            dq1, dq2, dq3 = dqm.unbind()
            dk0 = torch.empty_like(k0c)
            dkm = k0c.new_empty((3, BH, T, Ds))
            dk1, dk2, dk3 = dkm.unbind()
        dv = torch.empty_like(vc)

        block_q, block_k = tiles[-2:]
        num_k_blks = triton.cdiv(T, block_k)
        dg0_part = torch.empty((BH, num_k_blks, 3), device=q0c.device, dtype=torch.float32)
        dg1_part = torch.empty((BH, num_k_blks, 3), device=q0c.device, dtype=torch.float32)

        _flash_kpa_bwd_joint_kernel[(num_k_blks, BH)](
            q0c, k0c, q1c, k1c, q2c, k2c, q3c, k3c, vc, dOc,
            g0_bh, g1_bh, efree, drow,
            dq0, dq1, dq2, dq3,
            dk0, dk1, dk2, dk3, dv, dg0_part, dg1_part,
            q0c.stride(0), q0c.stride(1), q0c.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            efree.stride(0), efree.stride(1),
            T, num_k_blks,
            INV_SQRT_DS=1.0 / math.sqrt(Ds),
            INV_DS=1.0 / float(Ds),
            DS=Ds, DH=Dh,
            BLOCK_Q=block_q, BLOCK_K=block_k,
            DOT_PREC="tf32" if dot_prec == "bf16" else dot_prec,
            USE_BF16=dot_prec == "bf16", PER_KEY=variant == "reduce",
            BLOCK_SPAN=ctx.block_span,
            num_warps=launch[-2], num_stages=launch[-1],
        )

        dg0 = dg0_part.view(B, H, num_k_blks, 3).sum(dim=(0, 2)).view(1, H, 3, 1, 1)
        dg1 = dg1_part.view(B, H, num_k_blks, 3).sum(dim=(0, 2)).view(1, H, 3, 1, 1)
        if direct:
            return (dq.view(B, H, T, 4*Ds).to(q0c.dtype), dk.view(B, H, T, 4*Ds),
                    dv.view(B, H, T, Dh), dg0, dg1, None, None, None, None, None, None)
        common = (dq0.view(B, H, T, Ds), dk0.view(B, H, T, Ds),
                  dv.view(B, H, T, Dh), dg0, dg1, None, None, None, None, None, None)
        return common + tuple(x.view(3, B, H, T, Ds).permute(1, 2, 0, 3, 4) for x in (dqm, dkm))


def flash_kpa_joint(q0, k0, qm, km, v, gamma0, gamma1, dot_prec="tf32", *,
                    tiles=(32, 32, 32, 16), launch=(4, 1, 2, 1)):
    """Drop-in for ``flash_kpa_triton(..., variant='reuse')`` with a joint backward.

    FP32 inputs only; ``dot_prec`` is 'tf32' or 'ieee' (BF16 is not supported here).
    """
    if not HAS_TRITON:
        raise RuntimeError("flash_kpa_joint requires Triton")
    _check_options("reuse", tiles, launch, dot_prec, "plain", 512)
    if dot_prec == "bf16":
        raise ValueError("flash_kpa_joint supports FP32 storage with 'tf32' or 'ieee' dots")
    b, h, t, ds = q0.shape
    if (ds != 16 or k0.shape != q0.shape or qm.shape != (b, h, 3, t, ds)
            or km.shape != qm.shape or v.shape != (b, h, t, 64)
            or gamma0.shape != (1, h, 3, 1, 1) or gamma1.shape != gamma0.shape
            or min(b, h, t) <= 0):
        raise ValueError("Expected M=3, Ds=16, Dh=64 and one rate per head/stage")
    if any(x.device != q0.device or x.dtype != torch.float32
           for x in (q0, k0, qm, km, v, gamma0, gamma1)):
        raise ValueError("Flash-KPA requires colocated FP32 inputs")
    return _FlashKPAJointFunction.apply(q0, k0, v, gamma0, gamma1, dot_prec, "reuse",
                                        tuple(tiles), tuple(launch), "plain", 512, qm, km)
