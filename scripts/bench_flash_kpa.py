#!/usr/bin/env python3
"""GPU verification & micro/end-to-end benchmark for Flash-KPA (SRAM-tiled Triton kernel).
Runs on a single rented GPU (e.g., RTX 5090):
  1. Measures numerical error (forward + all 7 gradients) vs eager fp32 KPA
  2. Benchmarks attention layer fwd+bwd latency & peak VRAM across T=256, 512, 1024, 2048, 4096
  3. Benchmarks full 125M (123.55M) model training throughput (tok/s) & VRAM vs Eager KPA & SDPA
Default output is results_repro/flash_kpa_bench.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from lab.model import ModelConfig, build_model_and_optimizer
from lab.registry import load_all_plugins
from lab.flash_kpa import flash_kpa_triton, HAS_TRITON
from lab.plugins.v3_iso_ablations import _proofread_core_eager, IsoKineticProofreadingAttention


def test_correctness(device, dot_prec="ieee"):
    torch.manual_seed(42)
    B, H, T, Ds, Dh = 2, 6, 137, 16, 64
    q0 = torch.randn(B, H, T, Ds, device=device, dtype=torch.float32, requires_grad=True)
    k0 = torch.randn(B, H, T, Ds, device=device, dtype=torch.float32, requires_grad=True)
    qm = torch.randn(B, H, 3, T, Ds, device=device, dtype=torch.float32, requires_grad=True)
    km = torch.randn(B, H, 3, T, Ds, device=device, dtype=torch.float32, requires_grad=True)
    v  = torch.randn(B, H, T, Dh, device=device, dtype=torch.float32, requires_grad=True)
    g0_raw = torch.randn(1, H, 3, 1, 1, device=device, dtype=torch.float32, requires_grad=True)
    g1_raw = torch.randn(1, H, 3, 1, 1, device=device, dtype=torch.float32, requires_grad=True)
    dO = torch.randn(B, H, T, Dh, device=device, dtype=torch.float32)

    cm = torch.tril(torch.ones(T, T, device=device, dtype=torch.float32))
    O_ref = _proofread_core_eager(q0, k0, qm, km, v, g0_raw, g1_raw, cm, 3, Ds, True, True)
    (O_ref * dO).sum().backward()
    ref_grads = [q0.grad.clone(), k0.grad.clone(), qm.grad.clone(), km.grad.clone(), v.grad.clone(), g0_raw.grad.clone(), g1_raw.grad.clone()]

    # Triton path
    t_in = [x.detach().clone().requires_grad_(True) for x in (q0, k0, qm, km, v, g0_raw, g1_raw)]
    q0t, k0t, qmt, kmt, vt, g0rt, g1rt = t_in
    g0t = F.softplus(g0rt) + 1e-3
    g1t = F.softplus(g1rt)
    O_tri = flash_kpa_triton(q0t, k0t, qmt, kmt, vt, g0t, g1t, dot_prec=dot_prec)
    (O_tri * dO).sum().backward()

    names = ["dq0", "dk0", "dqm", "dkm", "dv", "dg0raw", "dg1raw"]
    errs = {"O_max_abs": float((O_ref.detach() - O_tri.detach()).abs().max().item())}
    for n, rg, ti in zip(names, ref_grads, t_in):
        errs[f"{n}_max_abs"] = float((rg - ti.grad).abs().max().item())
        errs[f"{n}_rel"] = float((rg - ti.grad).abs().max().item() / (rg.abs().max().item() + 1e-8))
    return errs


def bench_attn_layer(device, B, H, T, Dh=64, iters=20, warmup=5):
    Ds = Dh // 4
    res = {}

    def run_one(mode):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        q0 = torch.randn(B, H, T, Ds, device=device, dtype=torch.float32, requires_grad=True)
        k0 = torch.randn(B, H, T, Ds, device=device, dtype=torch.float32, requires_grad=True)
        qm = torch.randn(B, H, 3, T, Ds, device=device, dtype=torch.float32, requires_grad=True)
        km = torch.randn(B, H, 3, T, Ds, device=device, dtype=torch.float32, requires_grad=True)
        v  = torch.randn(B, H, T, Dh, device=device, dtype=torch.float32, requires_grad=True)
        g0_raw = torch.zeros(1, H, 3, 1, 1, device=device, dtype=torch.float32, requires_grad=True)
        g1_raw = torch.zeros(1, H, 3, 1, 1, device=device, dtype=torch.float32, requires_grad=True)
        cm = torch.tril(torch.ones(T, T, device=device, dtype=torch.float32))
        q_sd = torch.randn(B, H, T, Dh, device=device, dtype=torch.bfloat16, requires_grad=True)
        k_sd = torch.randn(B, H, T, Dh, device=device, dtype=torch.bfloat16, requires_grad=True)
        v_sd = torch.randn(B, H, T, Dh, device=device, dtype=torch.bfloat16, requires_grad=True)

        def step():
            if mode == "sdpa_bf16":
                o = F.scaled_dot_product_attention(q_sd, k_sd, v_sd, is_causal=True)
                o.sum().backward()
                q_sd.grad = k_sd.grad = v_sd.grad = None
            elif mode == "eager_ckpt":
                from torch.utils.checkpoint import checkpoint
                o = checkpoint(_proofread_core_eager, q0, k0, qm, km, v, g0_raw, g1_raw, cm, 3, Ds, True, True, use_reentrant=False)
                o.sum().backward()
                q0.grad = k0.grad = qm.grad = km.grad = v.grad = g0_raw.grad = g1_raw.grad = None
            elif mode.startswith("triton_"):
                prec = mode.split("_", 1)[1]
                g0 = F.softplus(g0_raw) + 1e-3
                g1 = F.softplus(g1_raw)
                o = flash_kpa_triton(q0, k0, qm, km, v, g0, g1, dot_prec=prec)
                o.sum().backward()
                q0.grad = k0.grad = qm.grad = km.grad = v.grad = g0_raw.grad = g1_raw.grad = None

        try:
            for _ in range(warmup):
                step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                step()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            vram = torch.cuda.max_memory_allocated(device) / 1e6
            return {"ms": round(ms, 3), "vram_mb": round(vram, 1), "ok": True}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:120]}"}

    for m in ["sdpa_bf16", "eager_ckpt", "triton_ieee", "triton_tf32", "triton_bf16"]:
        res[m] = run_one(m)
    return res


def bench_125m_e2e(device, mode: str, steps: int = 30, warmup: int = 5):
    load_all_plugins()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    idea_id = "BASELINE" if mode == "baseline_sdpa" else "IDEA-104-ISO"
    cfg = ModelConfig(vocab_size=50257, d_model=768, n_layers=12, n_heads=12, d_ff=2048, max_seq_len=512, idea_id=idea_id)
    model, opt = build_model_and_optimizer(cfg, lr=1.5e-3, weight_decay=0.01)
    model.to(device)
    if mode.startswith("kpa_triton_"):
        prec = mode.split("_")[-1]
        for blk in model.blocks:
            if isinstance(blk.attn, IsoKineticProofreadingAttention):
                blk.attn.use_flash_triton = True
                blk.attn.flash_dot_prec = prec
    elif mode == "kpa_eager":
        for blk in model.blocks:
            if isinstance(blk.attn, IsoKineticProofreadingAttention):
                blk.attn.use_flash_triton = False

    B, T, grad_accum = 8, 512, 4
    x = torch.randint(0, 50257, (B, T), device=device)
    y = torch.randint(0, 50257, (B, T), device=device)

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            (loss / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    for _ in range(warmup):
        one_step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        one_step()
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    toks = steps * B * T * grad_accum
    vram = torch.cuda.max_memory_allocated(device) / 1e6
    del model, opt
    return {"tok_s": round(toks / sec, 1), "ms_step": round(sec * 1000.0 / steps, 1), "vram_mb": round(vram, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results_repro"))
    args = parser.parse_args()
    if not HAS_TRITON or not torch.cuda.is_available():
        parser.error("Flash-KPA benchmarks require CUDA and Triton")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "has_triton": HAS_TRITON,
    }
    print(f"[FLASH_KPA] GPU={out['gpu']} torch={out['torch']} triton={HAS_TRITON}", flush=True)

    print("[1/3] Correctness tests (ieee & tf32)...", flush=True)
    out["correctness_ieee"] = test_correctness(device, "ieee")
    out["correctness_tf32"] = test_correctness(device, "tf32")
    out["correctness_bf16"] = test_correctness(device, "bf16")
    print("  ieee:", out["correctness_ieee"], flush=True)
    print("  tf32:", out["correctness_tf32"], flush=True)
    print("  bf16:", out["correctness_bf16"], flush=True)

    print("[2/3] Micro-benchmark across T=256..4096 (H=12, Dh=64)...", flush=True)
    out["micro"] = {}
    for B, T in [(8, 256), (8, 512), (4, 1024), (2, 2048), (1, 4096)]:
        r = bench_attn_layer(device, B, 12, T, Dh=64, iters=15, warmup=4)
        out["micro"][f"B{B}_T{T}"] = r
        print(f"  B={B} T={T}: {r}", flush=True)

    print("[3/3] End-to-end 125M training throughput (B=8, T=512, grad_accum=4)...", flush=True)
    out["e2e_125m"] = {}
    for m in ["baseline_sdpa", "kpa_eager", "kpa_triton_ieee", "kpa_triton_tf32", "kpa_triton_bf16"]:
        r = bench_125m_e2e(device, m, steps=20, warmup=4)
        out["e2e_125m"][m] = r
        print(f"  {m:18s}: {r}", flush=True)

    p = args.out_dir / "flash_kpa_bench.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE_FLASH_BENCH] saved {p}", flush=True)


if __name__ == "__main__":
    main()
