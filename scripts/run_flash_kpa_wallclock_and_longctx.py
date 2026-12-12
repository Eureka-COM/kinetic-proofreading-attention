#!/usr/bin/env python3
"""125M Flash-KPA (triton_tf32) end-to-end verification + Equal Wall-Clock Shootout + Long-Context Extrapolation.
Runs on a single RTX 5090 (~36 min total):
  1. Train 125M IDEA-104-ISO (Flash-KPA triton_tf32, lr=1.5e-3, s=42, 2500 steps) -> record exact wall-clock sec T_kpa
     + evaluate WT103 test PPL at T=512, 1024, 2048, 4096 + GSM8K CL (300 steps)
  2. Train 125M BASELINE (SDPA, lr=1.0e-3, s=42) for an estimated matching duration
     using the recorded RTX 5090 baseline throughput and measured KPA throughput.
     + evaluate WT103 test PPL at T=512, 1024, 2048, 4096 + GSM8K CL
  3. Train 125M ABL-104-GATE (Qwen3-Next, lr=6.0e-4, s=42) for approximately 96% of baseline steps.
     + evaluate WT103 test PPL at T=512, 1024, 2048, 4096 + GSM8K CL
Default output is results_repro/flash_kpa_wallclock_longctx.json.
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

from lab.flash_kpa import HAS_TRITON
from lab.model import ModelConfig, build_model_and_optimizer, precompute_rope
from lab.registry import load_all_plugins
from lab.tasks_v3 import PublicTokenDataset
from run_bench_v3 import train_lm_steps, eval_full_split, diagnose_rep


@torch.no_grad()
def eval_long_context(model, wt_test_path: str, lengths=(512, 1024, 2048, 4096), device=torch.device("cuda")):
    """Evaluate zero-shot perplexity at T=512, 1024, 2048, 4096 by extending RoPE buffers dynamically."""
    model.eval()
    res = {}
    max_len = max(lengths)
    # Dynamically extend RoPE & causal_mask buffers across all attention layers
    for blk in model.blocks:
        attn = blk.attn
        if hasattr(attn, "rope_cos"):
            d_rope = attn.rope_cos.shape[-1] * 2
            cos, sin = precompute_rope(d_rope, max_len)
            attn.rope_cos = cos.to(device)
            attn.rope_sin = sin.to(device)
        if hasattr(attn, "causal_mask"):
            attn.causal_mask = torch.tril(torch.ones(max_len, max_len, device=device, dtype=torch.float32))

    for T in lengths:
        ds = PublicTokenDataset(wt_test_path, T, seed=0)
        bs = max(1, 4096 // T)  # keep ~4096 tokens per eval batch
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ev = eval_full_split(model, ds, bs, device, torch.bfloat16, max_windows=0)
        ev["vram_mb"] = round(torch.cuda.max_memory_allocated(device) / 1e6, 1)
        res[str(T)] = ev
        print(f"    [LONG_CTX T={T:4d}] ppl={ev['ppl']:8.3f} loss={ev['loss']:.4f} tok={ev['tokens']} vram={ev['vram_mb']}MB", flush=True)
    return res


def run_one(idea_id: str, lr: float, steps_lm: int, wt_train_path: str, wt_val_obj, wt_test_obj, wt_test_path: str, gsm_train_path: str, gsm_test_obj, device, seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cfg = ModelConfig(vocab_size=50257, d_model=768, n_layers=12, n_heads=12, d_ff=2048, max_seq_len=512, idea_id=idea_id)
    model, opt = build_model_and_optimizer(cfg, lr=lr, weight_decay=0.01)
    model.to(device)

    wt_tr = PublicTokenDataset(wt_train_path, 512, seed=seed)
    print(f"[TRAIN] {idea_id} lr={lr:.1e} steps={steps_lm} seed={seed} ...", flush=True)
    st_a = train_lm_steps(
        model, opt, wt_tr, steps_lm, lr,
        batch_size=8, grad_accum=4, device=device, amp_dtype=torch.bfloat16,
        val_ds=wt_val_obj, eval_every=500,
    )
    vram_mb = round(torch.cuda.max_memory_allocated(device) / 1e6, 1)
    ev_test = eval_full_split(model, wt_test_obj, 8, device, torch.bfloat16, max_windows=0)
    rep = diagnose_rep(model, wt_val_obj, device, torch.bfloat16)
    print(f"  [PHASE_A] {idea_id} steps={steps_lm} | WT_test={ev_test['ppl']} er={rep['eff_rank']} | {st_a['tok_s']:.0f}tok/s {st_a['sec']}s {vram_mb}MB", flush=True)

    long_ctx = eval_long_context(model, wt_test_path, (512, 1024, 2048, 4096), device=device)

    # Restore max_seq_len=512 buffers (fine even kept at 4096 since sliced [:T]) and run GSM8K CL
    gsm_tr = PublicTokenDataset(gsm_train_path, 512, seed=seed + 1000)
    st_b = train_lm_steps(
        model, opt, gsm_tr, 300, lr * 0.5,
        batch_size=8, grad_accum=4, device=device, amp_dtype=torch.bfloat16,
    )
    ev_wt_after = eval_full_split(model, wt_test_obj, 8, device, torch.bfloat16, max_windows=0)
    ev_gsm_after = eval_full_split(model, gsm_test_obj, 8, device, torch.bfloat16, max_windows=0)
    fg = round(ev_wt_after["loss"] - ev_test["loss"], 4)
    print(f"  [PHASE_B] {idea_id} | ForgetΔL={fg} GSM_ppl={ev_gsm_after['ppl']}", flush=True)

    del model, opt
    torch.cuda.empty_cache()
    return {
        "idea_id": idea_id,
        "lr": lr,
        "seed": seed,
        "steps_lm": steps_lm,
        "tokens_lm": st_a["tokens"],
        "train_sec": st_a["sec"],
        "tok_s": st_a["tok_s"],
        "vram_mb": vram_mb,
        "wt_test_ppl": ev_test["ppl"],
        "wt_test_loss": ev_test["loss"],
        "eff_rank": rep["eff_rank"],
        "curve": st_a["curve"],
        "long_ctx": long_ctx,
        "forgetting_test_loss": fg,
        "gsm_after_ppl": ev_gsm_after["ppl"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results_repro"))
    args = parser.parse_args()
    if not HAS_TRITON or not torch.cuda.is_available():
        parser.error("Flash-KPA benchmarks require CUDA and Triton")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "flash_kpa_wallclock_longctx.json"
    load_all_plugins()
    device = torch.device("cuda")
    dd = Path("data_v3")
    wt_train = str(dd / "wt103_train.bin.zst")
    wt_test = str(dd / "wt103_test.bin.zst")
    gsm_train = str(dd / "gsm8k_train.bin.zst")
    wt_val_obj = PublicTokenDataset(str(dd / "wt103_val.bin.zst"), 512, seed=0)
    wt_test_obj = PublicTokenDataset(wt_test, 512, seed=0)
    gsm_test_obj = PublicTokenDataset(str(dd / "gsm8k_test.bin.zst"), 512, seed=0)

    out = {"gpu": torch.cuda.get_device_name(0), "runs": {}}

    # 1. Flash-KPA (triton_tf32) 2500 steps
    r_kpa = run_one("IDEA-104-ISO", 1.5e-3, 2500, wt_train, wt_val_obj, wt_test_obj, wt_test, gsm_train, gsm_test_obj, device, seed=42)
    out["runs"]["kpa_flash_2500"] = r_kpa
    output.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 2. Estimate baseline steps for the KPA time budget.
    # From bench: baseline_sdpa ~ 102k tok/s, flash_kpa ~ 59.5k tok/s -> ~1.72x steps = 4300 steps
    base_steps = int(round(2500 * (102431.5 / max(1.0, r_kpa["tok_s"]))))
    base_steps = max(2500, min(5500, (base_steps // 100) * 100))
    r_base = run_one("BASELINE", 1.0e-3, base_steps, wt_train, wt_val_obj, wt_test_obj, wt_test, gsm_train, gsm_test_obj, device, seed=42)
    out["runs"]["baseline_wallclock"] = r_base
    output.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 3. Estimate gate steps using the recorded throughput ratio.
    gate_steps = int(round(base_steps * 0.96))
    gate_steps = max(2500, min(5500, (gate_steps // 100) * 100))
    r_gate = run_one("ABL-104-GATE", 6.0e-4, gate_steps, wt_train, wt_val_obj, wt_test_obj, wt_test, gsm_train, gsm_test_obj, device, seed=42)
    out["runs"]["gate_wallclock"] = r_gate
    output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[ALL_WALLCLOCK_LONGCTX_DONE]", flush=True)


if __name__ == "__main__":
    main()
