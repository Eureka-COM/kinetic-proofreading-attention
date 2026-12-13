#!/usr/bin/env python3
"""Suite V3 paper-grade benchmark runner (arXiv / workshop compliance):
  - Public GPT-2 BPE datasets (vocab=50257): WikiText-103 (LM) -> GSM8K (Continual Learning)
  - Full-split deterministic official validation & test PPL (zero eval sampling variance)
  - Supports multi-seed runs, LR sweeps, gradient accumulation, 33M & 125M scales
  - Also supports --mode diag for 3-seed confirmation on diagnostic arenas (state_track, robust_neg, order_anagram)
"""
import argparse
import json
import math
import time
import traceback
from pathlib import Path
import torch
import torch.nn.functional as F

from lab.kpa_local import LocalGainAttention
from lab.model import ModelConfig, build_model_and_optimizer
from lab.registry import load_all_plugins, REGISTRY
from lab.tasks_v3 import PublicTokenDataset
from lab.tasks_v2 import SuiteV2Sampler

SCALES = {
    "33m":  dict(d_model=384, n_layers=8,  n_heads=6,  d_ff=1024, seq_len=256, vocab_size=50257),
    "125m": dict(d_model=768, n_layers=12, n_heads=12, d_ff=2048, seq_len=512, vocab_size=50257),
    "diag": dict(d_model=256, n_layers=6,  n_heads=4,  d_ff=768,  seq_len=128, vocab_size=512),
}


def pick_amp_dtype(device: torch.device, pref: str):
    if device.type != "cuda" or pref == "fp32":
        return None
    if pref == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if pref == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def set_lr(opt, lr: float):
    for g in opt.param_groups:
        g["lr"] = lr


def train_lm_steps(
    model, opt, ds: PublicTokenDataset, steps: int, base_lr: float,
    batch_size: int, grad_accum: int, device: torch.device, amp_dtype,
    warmup_frac: float = 0.06, min_lr_ratio: float = 0.1,
    val_ds: PublicTokenDataset = None, eval_every: int = 0,
):
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    t0 = time.time()
    warmup = max(10, int(steps * warmup_frac))
    tokens = 0
    nan_steps = 0
    curve = []

    for step in range(1, steps + 1):
        if step <= warmup:
            lr = base_lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))
        set_lr(opt, lr)

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        bad = False
        for _ in range(grad_accum):
            x, y = ds.sample_batch(batch_size, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            if not torch.isfinite(loss):
                bad = True
                break
            scaled_loss = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_loss += float(loss.item()) / grad_accum
            tokens += int(x.numel())

        if bad:
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            if nan_steps >= 5:
                raise RuntimeError(f"NaN/Inf diverged at step {step}")
            continue

        if scaler.is_enabled():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if val_ds is not None and eval_every > 0 and (step % eval_every == 0 or step == steps):
            ev = eval_full_split(model, val_ds, batch_size, device, amp_dtype, max_windows=256)
            curve.append({"step": step, "train_loss": round(step_loss, 4), "val_loss": ev["loss"], "val_ppl": ev["ppl"]})
            model.train()

    sec = max(1e-6, time.time() - t0)
    return {
        "steps": steps,
        "tokens": tokens,
        "sec": round(sec, 2),
        "tok_s": round(tokens / sec, 1),
        "nan_steps": nan_steps,
        "curve": curve,
    }


@torch.no_grad()
def eval_full_split(model, ds: PublicTokenDataset, batch_size: int, device: torch.device, amp_dtype, max_windows: int = 0):
    model.eval()
    tot_nll = 0.0
    tot_tok = 0
    for x, y in ds.iter_eval_batches(batch_size, device, max_windows=max_windows):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        tot_nll += float(nll.item())
        tot_tok += int(y.numel())
    avg_loss = tot_nll / max(1, tot_tok)
    return {
        "loss": round(avg_loss, 4),
        "ppl": round(math.exp(min(20.0, avg_loss)), 3),
        "tokens": tot_tok,
    }


@torch.no_grad()
def diagnose_rep(model, ds: PublicTokenDataset, device: torch.device, amp_dtype):
    model.eval()
    captured = {}
    def hook(_m, _inp, out):
        captured["h"] = out.detach().float()
    handle = model.norm_f.register_forward_hook(hook)
    try:
        x, _ = next(ds.iter_eval_batches(4, device, max_windows=4))
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            _ = model(x)
        h = captured["h"]  # [B, T, D]
        flat = h.reshape(-1, h.size(-1))[:512]
        c = flat - flat.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(c)
        p = (s * s) / (s.pow(2).sum() + 1e-12)
        eff_rank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())
        h0 = F.normalize(h[0], dim=-1)
        sim = h0 @ h0.T
        T = sim.size(0)
        off_diag = (sim.sum() - T) / max(1, T * (T - 1))
        return {"eff_rank": round(eff_rank, 2), "mean_cos_sim": round(float(off_diag.item()), 4)}
    finally:
        handle.remove()


def run_lm_cl(idea_id: str, seed: int, lr: float, args, datasets: dict) -> dict:
    device = torch.device(args.device)
    amp_dtype = pick_amp_dtype(device, args.amp)
    sc = SCALES[args.scale]
    spec = REGISTRY.get(idea_id)
    cfg = ModelConfig(
        vocab_size=sc["vocab_size"], d_model=sc["d_model"], n_layers=sc["n_layers"],
        n_heads=sc["n_heads"], d_ff=sc["d_ff"], max_seq_len=sc["seq_len"], idea_id=idea_id,
    )
    out = {
        "suite": "v3_lm_cl",
        "scale": args.scale,
        "idea_id": idea_id,
        "title_ja": spec.title_ja if spec else "Baseline Transformer (RoPE+RMSNorm+SwiGLU)",
        "component": spec.component if spec else "BASELINE",
        "seed": seed,
        "lr": lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "eff_batch_tokens": args.batch_size * args.grad_accum * sc["seq_len"],
        "status": "OK",
        "device": str(device),
        "amp_dtype": str(amp_dtype),
    }
    t_all = time.time()
    try:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats(device)
        model, opt = build_model_and_optimizer(cfg, lr=lr, weight_decay=args.weight_decay)
        backend = getattr(args, "kpa_backend", "auto")
        if backend in ("eager", "flash"):
            for blk in model.blocks:
                if hasattr(blk.attn, "use_flash_triton"):
                    blk.attn.use_flash_triton = backend == "flash"
        local_layers = [blk.attn for blk in model.blocks if isinstance(blk.attn, LocalGainAttention)
                        and blk.attn.gain_mode in ("self", "norm", "tangent")]
        if backend == "flash" and local_layers:
            from lab.flash_kpa import HAS_TRITON
            if device.type != "cuda" or not HAS_TRITON:
                raise RuntimeError("Fused local gains require CUDA and Triton")
            for layer in local_layers:
                layer.use_fused_gain = True
            out.update(flash_variant=idea_id, flash_precision="fp32 gain")
        fixed_routes = ("KPA-PROOF", "KPA-PROOF-CONST", "KPA-PROOF-FIXED")
        direct = getattr(args, "flash_direct", False)
        if direct and idea_id != "KPA-MATCHED":
            raise ValueError("--flash-direct supports KPA-MATCHED only")
        if backend == "flash" and idea_id in (
                "IDEA-104-ISO", "KPA-MATCHED", "KPA-DOT-MASS", "KPA-FAR", "KPA-FAR-MASS", *fixed_routes):
            from lab.flash_kpa import DEFAULT_LAUNCH, DEFAULT_TILES, HAS_TRITON
            if device.type != "cuda" or not HAS_TRITON:
                raise RuntimeError("Explicit Flash-KPA requires CUDA and Triton")
            variant = ("fixed" if idea_id in fixed_routes
                       else getattr(args, "flash_variant", "legacy"))
            tiles = tuple(getattr(args, "flash_tiles", None) or DEFAULT_TILES)
            tiles += tuple(getattr(args, "flash_dkv_tiles", None) or ())
            launch = tuple(getattr(args, "flash_launch", None) or DEFAULT_LAUNCH)
            launch += tuple(getattr(args, "flash_dkv_launch", None) or ())
            for blk in model.blocks:
                if direct:
                    blk.attn.flash_dot_prec = getattr(args, "flash_dot_prec", "tf32")
                    blk.attn.flash_direct = True
                    blk.attn.flash_layout = getattr(args, "flash_layout", None)
                    blk.attn.flash_joint = getattr(args, "flash_joint", False)
                blk.attn.flash_variant = variant
                blk.attn.flash_tiles = tiles
                blk.attn.flash_launch = launch
            out.update(flash_variant=variant, flash_tiles=tiles, flash_launch=launch, flash_precision="tf32")
            if direct:
                out.update(flash_direct=True, flash_precision=getattr(args, "flash_dot_prec", "tf32"),
                           flash_layout=getattr(args, "flash_layout", None),
                           flash_joint=getattr(args, "flash_joint", False))
        model.to(device)
        out["params_total"] = sum(p.numel() for p in model.parameters())
        out["params_non_emb"] = out["params_total"] - model.tok_emb.weight.numel()

        # Re-seed train samplers per run seed
        wt_tr = PublicTokenDataset(datasets["wt_train"], sc["seq_len"], seed=seed * 100 + 1)
        gsm_tr = PublicTokenDataset(datasets["gsm_train"], sc["seq_len"], seed=seed * 100 + 2)
        wt_val = datasets["wt_val_obj"]
        wt_test = datasets["wt_test_obj"]
        gsm_test = datasets["gsm_test_obj"]

        # Phase A: Public WikiText-103 Language Modeling
        st_a = train_lm_steps(
            model, opt, wt_tr, args.steps_lm, lr, args.batch_size, args.grad_accum,
            device, amp_dtype, val_ds=wt_val, eval_every=args.eval_every,
        )
        ev_wt_val_a = eval_full_split(model, wt_val, args.eval_batch_size, device, amp_dtype, max_windows=args.max_eval_windows)
        ev_wt_test_a = eval_full_split(model, wt_test, args.eval_batch_size, device, amp_dtype, max_windows=args.max_eval_windows)
        ev_gsm_before = eval_full_split(model, gsm_test, args.eval_batch_size, device, amp_dtype, max_windows=args.max_eval_windows)
        rep = diagnose_rep(model, wt_val, device, amp_dtype)
        vram_mb = round(torch.cuda.max_memory_allocated(device) / 1048576.0, 1) if device.type == "cuda" else 0.0

        out["phase_a_wt103"] = {
            **st_a,
            "val_loss": ev_wt_val_a["loss"], "val_ppl": ev_wt_val_a["ppl"],
            "test_loss": ev_wt_test_a["loss"], "test_ppl": ev_wt_test_a["ppl"],
            "gsm_zeroshot_loss": ev_gsm_before["loss"], "gsm_zeroshot_ppl": ev_gsm_before["ppl"],
            **rep,
            "vram_mb": vram_mb,
        }

        # Phase B: Public Continual Adaptation (WikiText-103 -> GSM8K) on same model & optimizer state
        if args.steps_cl > 0:
            st_b = train_lm_steps(
                model, opt, gsm_tr, args.steps_cl, lr * args.cl_lr_mult,
                args.batch_size, args.grad_accum, device, amp_dtype,
                warmup_frac=0.05, min_lr_ratio=0.1,
            )
            ev_wt_val_b = eval_full_split(model, wt_val, args.eval_batch_size, device, amp_dtype, max_windows=args.max_eval_windows)
            ev_wt_test_b = eval_full_split(model, wt_test, args.eval_batch_size, device, amp_dtype, max_windows=args.max_eval_windows)
            ev_gsm_after = eval_full_split(model, gsm_test, args.eval_batch_size, device, amp_dtype, max_windows=args.max_eval_windows)
            out["phase_b_cl_gsm8k"] = {
                **st_b,
                "wt_val_after_loss": ev_wt_val_b["loss"], "wt_val_after_ppl": ev_wt_val_b["ppl"],
                "wt_test_after_loss": ev_wt_test_b["loss"], "wt_test_after_ppl": ev_wt_test_b["ppl"],
                "forgetting_val_loss": round(ev_wt_val_b["loss"] - ev_wt_val_a["loss"], 4),
                "forgetting_test_loss": round(ev_wt_test_b["loss"] - ev_wt_test_a["loss"], 4),
                "forgetting_test_ppl": round(ev_wt_test_b["ppl"] - ev_wt_test_a["ppl"], 3),
                "gsm_after_loss": ev_gsm_after["loss"], "gsm_after_ppl": ev_gsm_after["ppl"],
                "gsm_gain_loss": round(ev_gsm_before["loss"] - ev_gsm_after["loss"], 4),
                "joint_loss": round(0.5 * (ev_wt_test_b["loss"] + ev_gsm_after["loss"]), 4),
            }

        out["total_sec"] = round(time.time() - t_all, 2)
        del model, opt
    except Exception as e:
        out["status"] = "FAILED"
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc(limit=6)
        out["total_sec"] = round(time.time() - t_all, 2)
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def run_diag(idea_id: str, seed: int, lr: float, args) -> dict:
    """3-seed confirmation on diagnostic specialty arenas (state_track, robust_neg, order_anagram)."""
    from run_bench_v2 import train_loop, eval_loop
    device = torch.device(args.device)
    amp_dtype = pick_amp_dtype(device, args.amp)
    sc = SCALES["diag"]
    spec = REGISTRY.get(idea_id)
    cfg = ModelConfig(
        vocab_size=sc["vocab_size"], d_model=sc["d_model"], n_layers=sc["n_layers"],
        n_heads=sc["n_heads"], d_ff=sc["d_ff"], max_seq_len=sc["seq_len"], idea_id=idea_id,
    )
    out = {
        "suite": "v3_diag",
        "scale": "diag",
        "idea_id": idea_id,
        "title_ja": spec.title_ja if spec else "Baseline Transformer",
        "component": spec.component if spec else "BASELINE",
        "seed": seed,
        "lr": lr,
        "status": "OK",
        "arenas": {},
    }
    t_all = time.time()
    try:
        for idx, (aname, steps) in enumerate([("state_track", 800), ("robust_neg", 600), ("order_anagram", 600)]):
            torch.manual_seed(seed * 10 + idx)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed * 10 + idx)
            m, o = build_model_and_optimizer(cfg, lr=lr, weight_decay=args.weight_decay)
            m.to(device)
            out["params_total"] = sum(p.numel() for p in m.parameters())
            tr_s = SuiteV2Sampler(sc["seq_len"], sc["vocab_size"], None, seed=seed * 100 + idx)
            ev_s = SuiteV2Sampler(sc["seq_len"], sc["vocab_size"], None, seed=seed * 1000 + idx)
            if aname == "state_track":
                st = train_loop(m, o, lambda: tr_s.sample_state_track(args.batch_size, device),
                                steps, lr, device, amp_dtype, max_sec=240.0)
                ev = eval_loop(m, lambda: ev_s.sample_state_track(args.batch_size, device), device, amp_dtype, 20)
                out["arenas"][aname] = {**st, **ev}
            elif aname == "robust_neg":
                st = train_loop(m, o, lambda: tr_s.sample_robust_neg(args.batch_size, device, 0.0),
                                steps, lr, device, amp_dtype, max_sec=240.0)
                ev_c = eval_loop(m, lambda: ev_s.sample_robust_neg(args.batch_size, device, 0.0), device, amp_dtype, 20)
                ev_n = eval_loop(m, lambda: ev_s.sample_robust_neg(args.batch_size, device, 0.15), device, amp_dtype, 20)
                out["arenas"][aname] = {**st, "clean_acc": ev_c["acc"], "noisy15_acc": ev_n["acc"], "noisy15_loss": ev_n["loss"]}
            elif aname == "order_anagram":
                st = train_loop(m, o, lambda: tr_s.sample_order_anagram(args.batch_size, device),
                                steps, lr, device, amp_dtype, max_sec=240.0)
                ev = eval_loop(m, lambda: ev_s.sample_order_anagram(args.batch_size, device), device, amp_dtype, 20)
                out["arenas"][aname] = {**st, **ev}
            del m, o
        out["total_sec"] = round(time.time() - t_all, 2)
    except Exception as e:
        out["status"] = "FAILED"
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc(limit=6)
        out["total_sec"] = round(time.time() - t_all, 2)
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lm_cl", "diag"], default="lm_cl")
    ap.add_argument("--scale", choices=["33m", "125m", "diag"], default="33m")
    ap.add_argument("--ideas", default="", help="Comma-separated idea IDs")
    ap.add_argument("--job-file", default="", help="Optional JSON file of [idea_id, lr, seed] triples")
    ap.add_argument("--seeds", default="42,137,2026", help="Comma-separated seeds")
    ap.add_argument("--lrs", default="6e-4", help="Comma-separated learning rates")
    ap.add_argument("--shard", default="0/1", help="Job-level shard i/N over (idea, lr, seed) tuples")
    ap.add_argument("--steps-lm", type=int, default=2500)
    ap.add_argument("--steps-cl", type=int, default=400)
    ap.add_argument("--cl-lr-mult", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--max-eval-windows", type=int, default=0, help="0 = all complete windows in the official split")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--data-dir", default="data_v3")
    ap.add_argument("--wt-train-file", default="wt103_train_30m.bin.zst")
    ap.add_argument("--out-dir", default="results_repro")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", default="auto")
    ap.add_argument("--kpa-backend", choices=["auto", "eager", "flash"], default="auto",
                    help="KPA attention backend: auto (Triton if available), eager (matches Table 2), or flash")
    ap.add_argument("--flash-variant", choices=["legacy", "packed", "reuse", "key_major", "reduce", "key_reduce"], default="legacy",
                    help="Dynamic KPA implementation. KPA-PROOF variants use fixed normalization.")
    ap.add_argument("--flash-tiles", type=int, nargs=4, choices=[16, 32, 64, 128],
                    metavar=("FQ", "FK", "BQ", "BK"), help="Forward and backward query/key tile sizes")
    ap.add_argument("--flash-dkv-tiles", type=int, nargs=2, choices=[16, 32, 64, 128],
                    metavar=("Q", "K"), help="Override the dKV tile shape independently of dQ")
    ap.add_argument("--flash-launch", type=int, nargs=4, metavar=("FW", "FS", "BW", "BS"),
                    help="Forward warps/stages, backward warps/stages")
    ap.add_argument("--flash-direct", action="store_true",
                    help="KPA-MATCHED only. Read whole heads in their original FP32 or BF16 dtype")
    ap.add_argument("--flash-layout", choices=["fp32", "native"],
                    help="Fuse rotary packing for --flash-direct and choose head storage precision")
    ap.add_argument("--flash-dot-prec", choices=["tf32", "bf16", "ieee"], default="tf32",
                    help="Dot precision for --flash-direct, independent of head storage")
    ap.add_argument("--flash-joint", action="store_true",
                    help="Experimental non-deterministic joint backward with --flash-direct and variant reuse or reduce")
    ap.add_argument("--flash-dkv-launch", type=int, nargs=2, metavar=("W", "S"),
                    help="Override dKV warps and stages independently of dQ")
    args = ap.parse_args()
    if (args.flash_layout or args.flash_joint) and not args.flash_direct:
        ap.error("--flash-layout and --flash-joint require --flash-direct")
    if args.flash_dot_prec != "tf32" and not args.flash_direct:
        ap.error("--flash-dot-prec requires --flash-direct")
    if args.flash_joint and args.flash_variant not in ("reuse", "reduce"):
        ap.error("--flash-joint requires --flash-variant reuse or reduce")
    if args.flash_dkv_launch and (args.flash_dkv_launch[0] not in (2, 4, 8)
                                  or args.flash_dkv_launch[1] not in (1, 2, 3)):
        ap.error("Expected 2/4/8 warps and 1/2/3 stages for dKV")
    if args.flash_launch and (any(n not in (2, 4, 8) for n in args.flash_launch[::2])
                              or any(n not in (1, 2, 3) for n in args.flash_launch[1::2])):
        ap.error("Expected 2/4/8 warps and 1/2/3 stages")
    if (args.flash_variant != "legacy" or args.flash_tiles or args.flash_dkv_tiles
            or args.flash_launch or args.flash_dkv_launch or args.flash_direct) and (
            args.mode != "lm_cl" or args.kpa_backend != "flash"):
        ap.error("Flash variant and tile overrides require --mode lm_cl --kpa-backend flash")

    load_all_plugins()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.job_file:
        raw_jobs = json.loads(Path(args.job_file).read_text(encoding="utf-8"))
        jobs = [(str(x[0]), float(x[1]), int(x[2])) for x in raw_jobs]
    else:
        ideas = [x.strip() for x in args.ideas.split(",") if x.strip()]
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        lrs = [float(x.strip()) for x in args.lrs.split(",") if x.strip()]
        jobs = [(iid, lr, s) for iid in ideas for lr in lrs for s in seeds]
    si, st = map(int, args.shard.split("/"))
    my_jobs = [j for idx, j in enumerate(jobs) if idx % st == si]
    print(f"[V3 {args.mode}/{args.scale} shard {si}/{st}] device={args.device} jobs={len(my_jobs)}/{len(jobs)}", flush=True)

    datasets = None
    if args.mode == "lm_cl":
        sc = SCALES[args.scale]
        dd = Path(args.data_dir)
        datasets = {
            "wt_train": str(dd / args.wt_train_file),
            "gsm_train": str(dd / "gsm8k_train.bin.zst"),
            "wt_val_obj": PublicTokenDataset(str(dd / "wt103_val.bin.zst"), sc["seq_len"], seed=0),
            "wt_test_obj": PublicTokenDataset(str(dd / "wt103_test.bin.zst"), sc["seq_len"], seed=0),
            "gsm_test_obj": PublicTokenDataset(str(dd / "gsm8k_test.bin.zst"), sc["seq_len"], seed=0),
        }

    for iid, lr, seed in my_jobs:
        lr_tag = f"{lr:.2e}".replace("+", "")
        fname = f"{args.scale}_{iid}_lr{lr_tag}_s{seed}.json"
        out_path = out_dir / fname
        if args.skip_existing and out_path.exists():
            print(f"[SKIP_V3] {fname}", flush=True)
            continue
        print(f"[RUN_V3] {iid} scale={args.scale} lr={lr} seed={seed} ...", flush=True)
        if args.mode == "lm_cl":
            res = run_lm_cl(iid, seed, lr, args, datasets)
        else:
            res = run_diag(iid, seed, lr, args)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

        if res["status"] == "OK":
            if args.mode == "lm_cl":
                a = res["phase_a_wt103"]
                b = res.get("phase_b_cl_gsm8k", {})
                print(
                    f"[DONE_V3] {iid:14s} lr={lr_tag} s={seed} | "
                    f"WT_val={a['val_ppl']} WT_test={a['test_ppl']} (er={a['eff_rank']}) | "
                    f"ForgetΔL={b.get('forgetting_test_loss')} GSM_ppl={b.get('gsm_after_ppl')} | "
                    f"{a['tok_s']:.0f}tok/s {a['vram_mb']}MB {res['total_sec']}s",
                    flush=True,
                )
            else:
                ar = res["arenas"]
                print(
                    f"[DONE_V3_DIAG] {iid:14s} s={seed} | "
                    f"state={ar['state_track']['acc']} | neg={ar['robust_neg']['clean_acc']}/{ar['robust_neg']['noisy15_acc']} | "
                    f"anag={ar['order_anagram']['acc']} | {res['total_sec']}s",
                    flush=True,
                )
        else:
            print(f"[FAIL_V3] {iid:14s} lr={lr_tag} s={seed} | {res.get('error')}", flush=True)


if __name__ == "__main__":
    main()
