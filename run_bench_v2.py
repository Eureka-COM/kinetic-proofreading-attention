#!/usr/bin/env python3
"""Suite V2 runner: evaluates each idea independently across 6 dedicated arenas:
  1. real_lm (+ representation effective rank & cosine collapse diagnostic)
  2. continual (Domain A -> Domain B forgetting & plasticity)
  3. recall8 (8-pair associative recall)
  4. state_track (4-var x 8-op state tracking)
  5. robust_neg (clean & 15%-noisy negative exclusion)
  6. order_anagram (non-commutative 4-symbol braid/swap permutation tracking)
Supports per-arena time cap so ultra-slow sequential ideas never stall a worker.
"""
import argparse
import json
import math
import time
import traceback
from pathlib import Path
import torch
import torch.nn.functional as F

from lab.model import ModelConfig, build_model_and_optimizer
from lab.registry import list_idea_ids, REGISTRY
from lab.tasks_v2 import SuiteV2Sampler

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

def train_loop(model, opt, sample_fn, steps: int, base_lr: float, device, amp_dtype, max_sec: float = 240.0):
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    t0 = time.time()
    warmup = max(10, int(steps * 0.08))
    tokens = 0
    nan_steps = 0
    steps_done = 0
    for step in range(1, steps + 1):
        # Warmup + cosine decay to 0.1 * base_lr
        if step <= warmup:
            lr = base_lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        set_lr(opt, lr)

        x, y, _ = sample_fn()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        if not torch.isfinite(loss):
            nan_steps += 1
            if nan_steps >= 5:
                raise RuntimeError(f"NaN/Inf diverged at step {step}")
            continue
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        tokens += int(x.numel())
        steps_done = step
        if (time.time() - t0) >= max_sec:
            break
    sec = max(1e-6, time.time() - t0)
    return {"steps_done": steps_done, "sec": round(sec, 2), "tok_s": round(tokens / sec, 1), "nan_steps": nan_steps}

@torch.no_grad()
def eval_loop(model, sample_fn, device, amp_dtype, n_batches: int = 10):
    model.eval()
    tot_loss, tot_corr, tot_cnt = 0.0, 0, 0
    for _ in range(n_batches):
        x, y, mask = sample_fn()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        tot_loss += float(loss.item())
        valid = mask & (y != -100)
        tot_corr += int((logits.argmax(-1)[valid] == y[valid]).sum().item())
        tot_cnt += int(valid.sum().item())
    avg_loss = tot_loss / n_batches
    return {
        "loss": round(avg_loss, 4),
        "ppl": round(math.exp(min(20.0, avg_loss)), 3),
        "acc": round(tot_corr / max(1, tot_cnt), 4),
    }

@torch.no_grad()
def diagnose_representation(model, sample_fn, device, amp_dtype):
    """Measure final-layer effective rank (entropy of singular values) and pairwise cosine similarity."""
    model.eval()
    captured = {}
    def hook(_m, _inp, out):
        captured["h"] = out.detach().float()
    handle = model.norm_f.register_forward_hook(hook)
    try:
        x, _, _ = sample_fn()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            _ = model(x)
        h = captured["h"]  # [B, T, D]
        flat = h.reshape(-1, h.size(-1))
        flat = flat[:512]
        # Effective rank from singular values of centered features
        c = flat - flat.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(c)
        p = (s * s) / (s.pow(2).sum() + 1e-12)
        eff_rank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())
        # Mean off-diagonal cosine similarity across tokens (lower = less representation collapse)
        h0 = F.normalize(h[0], dim=-1)  # [T, D]
        sim = h0 @ h0.T
        T = sim.size(0)
        off_diag = (sim.sum() - T) / max(1, T * (T - 1))
        return {"eff_rank": round(eff_rank, 2), "mean_cos_sim": round(float(off_diag.item()), 4)}
    finally:
        handle.remove()

def run_idea_v2(idea_id: str, args) -> dict:
    device = torch.device(args.device)
    amp_dtype = pick_amp_dtype(device, args.amp)
    spec = REGISTRY.get(idea_id)
    cfg = ModelConfig(
        vocab_size=args.vocab_size, d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, d_ff=args.d_ff, max_seq_len=args.seq_len, idea_id=idea_id,
    )
    out = {
        "idea_id": idea_id,
        "title_ja": spec.title_ja if spec else "Baseline Transformer (RoPE+RMSNorm+SwiGLU)",
        "component": spec.component if spec else "BASELINE",
        "status": "OK",
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "arenas": {},
    }
    t_all = time.time()
    scale = args.step_scale
    arenas_req = [a.strip() for a in args.arenas.split(",") if a.strip()]

    def fresh_model(seed_offset: int):
        torch.manual_seed(args.seed + seed_offset)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + seed_offset)
            torch.cuda.reset_peak_memory_stats(device)
        m, o = build_model_and_optimizer(cfg, lr=args.lr, weight_decay=0.01)
        m.to(device)
        out["params"] = sum(p.numel() for p in m.parameters())
        return m, o

    try:
        # 1. real_lm + representation health
        if "real_lm" in arenas_req:
            m, o = fresh_model(101)
            tr_s = SuiteV2Sampler(args.seq_len, args.vocab_size, args.bin_path, seed=args.seed + 1)
            ev_s = SuiteV2Sampler(args.seq_len, args.vocab_size, args.bin_path, seed=args.seed + 1001)
            st = train_loop(m, o, lambda: tr_s.sample_real_lm(args.batch_size, device, "train"),
                            max(10, int(1500 * scale)), args.lr, device, amp_dtype, max_sec=args.max_sec_per_arena)
            ev = eval_loop(m, lambda: ev_s.sample_real_lm(args.batch_size, device, "val"), device, amp_dtype, args.eval_batches)
            diag = diagnose_representation(m, lambda: ev_s.sample_real_lm(min(4, args.batch_size), device, "val"), device, amp_dtype)
            vram = round(torch.cuda.max_memory_allocated(device) / 1048576.0, 1) if device.type == "cuda" else 0.0
            out["arenas"]["real_lm"] = {**st, **ev, **diag, "vram_mb": vram}
            del m, o

        # 2. continual learning (Domain A -> Domain B forgetting)
        if "continual" in arenas_req:
            m, o = fresh_model(202)
            tr_s = SuiteV2Sampler(args.seq_len, args.vocab_size, args.bin_path, seed=args.seed + 2)
            ev_s = SuiteV2Sampler(args.seq_len, args.vocab_size, args.bin_path, seed=args.seed + 2002)
            st_a = train_loop(m, o, lambda: tr_s.sample_real_lm(args.batch_size, device, "train"),
                              max(8, int(500 * scale)), args.lr, device, amp_dtype, max_sec=args.max_sec_per_arena * 0.6)
            ev_a_before = eval_loop(m, lambda: ev_s.sample_real_lm(args.batch_size, device, "val"), device, amp_dtype, args.eval_batches)
            st_b = train_loop(m, o, lambda: tr_s.sample_domain_b(args.batch_size, device),
                              max(8, int(400 * scale)), args.lr * 0.5, device, amp_dtype, max_sec=args.max_sec_per_arena * 0.5)
            ev_b_after = eval_loop(m, lambda: ev_s.sample_domain_b(args.batch_size, device), device, amp_dtype, args.eval_batches)
            ev_a_after = eval_loop(m, lambda: ev_s.sample_real_lm(args.batch_size, device, "val"), device, amp_dtype, args.eval_batches)
            out["arenas"]["continual"] = {
                "steps_a": st_a["steps_done"], "steps_b": st_b["steps_done"],
                "a_before_loss": ev_a_before["loss"], "a_after_loss": ev_a_after["loss"],
                "forgetting_delta": round(ev_a_after["loss"] - ev_a_before["loss"], 4),
                "b_after_loss": ev_b_after["loss"], "b_after_acc": ev_b_after["acc"],
            }
            del m, o

        # 3. recall8 (8-pair associative recall)
        if "recall8" in arenas_req:
            m, o = fresh_model(303)
            tr_s = SuiteV2Sampler(args.seq_len, args.vocab_size, None, seed=args.seed + 3)
            ev_s = SuiteV2Sampler(args.seq_len, args.vocab_size, None, seed=args.seed + 3003)
            st = train_loop(m, o, lambda: tr_s.sample_recall8(args.batch_size, device),
                            max(10, int(800 * scale)), args.lr, device, amp_dtype, max_sec=args.max_sec_per_arena)
            ev = eval_loop(m, lambda: ev_s.sample_recall8(args.batch_size, device), device, amp_dtype, args.eval_batches)
            out["arenas"]["recall8"] = {**st, **ev}
            del m, o

        # 4. state_track (4 vars x 8 ops)
        if "state_track" in arenas_req:
            m, o = fresh_model(404)
            tr_s = SuiteV2Sampler(args.seq_len, args.vocab_size, None, seed=args.seed + 4)
            ev_s = SuiteV2Sampler(args.seq_len, args.vocab_size, None, seed=args.seed + 4004)
            st = train_loop(m, o, lambda: tr_s.sample_state_track(args.batch_size, device),
                            max(10, int(800 * scale)), args.lr, device, amp_dtype, max_sec=args.max_sec_per_arena)
            ev = eval_loop(m, lambda: ev_s.sample_state_track(args.batch_size, device), device, amp_dtype, args.eval_batches)
            out["arenas"]["state_track"] = {**st, **ev}
            del m, o

        # 5. robust_neg (clean + 15% noisy exclusion)
        if "robust_neg" in arenas_req:
            m, o = fresh_model(505)
            tr_s = SuiteV2Sampler(args.seq_len, args.vocab_size, None, seed=args.seed + 5)
            ev_s = SuiteV2Sampler(args.seq_len, args.vocab_size, None, seed=args.seed + 5005)
            st = train_loop(m, o, lambda: tr_s.sample_robust_neg(args.batch_size, device, noise_rate=0.0),
                            max(10, int(600 * scale)), args.lr, device, amp_dtype, max_sec=args.max_sec_per_arena)
            ev_clean = eval_loop(m, lambda: ev_s.sample_robust_neg(args.batch_size, device, noise_rate=0.0), device, amp_dtype, args.eval_batches)
            ev_noisy = eval_loop(m, lambda: ev_s.sample_robust_neg(args.batch_size, device, noise_rate=0.15), device, amp_dtype, args.eval_batches)
            out["arenas"]["robust_neg"] = {
                **st, "clean_acc": ev_clean["acc"], "clean_loss": ev_clean["loss"],
                "noisy15_acc": ev_noisy["acc"], "noisy15_loss": ev_noisy["loss"],
            }
            del m, o

        # 6. order_anagram (non-commutative braid swap permutation)
        if "order_anagram" in arenas_req:
            m, o = fresh_model(606)
            tr_s = SuiteV2Sampler(args.seq_len, args.vocab_size, None, seed=args.seed + 6)
            ev_s = SuiteV2Sampler(args.seq_len, args.vocab_size, None, seed=args.seed + 6006)
            st = train_loop(m, o, lambda: tr_s.sample_order_anagram(args.batch_size, device),
                            max(10, int(600 * scale)), args.lr, device, amp_dtype, max_sec=args.max_sec_per_arena)
            ev = eval_loop(m, lambda: ev_s.sample_order_anagram(args.batch_size, device), device, amp_dtype, args.eval_batches)
            out["arenas"]["order_anagram"] = {**st, **ev}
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
    ap.add_argument("--ideas", default="all")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--arenas", default="real_lm,continual,recall8,state_track,robust_neg,order_anagram")
    ap.add_argument("--step-scale", type=float, default=1.0)
    ap.add_argument("--max-sec-per-arena", type=float, default=180.0)
    ap.add_argument("--out-dir", default="results_v2")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batches", type=int, default=10)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--bin-path", default="data/hq_balanced_10m.bin.zst")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ids = list_idea_ids(include_baseline=True)
    selected = all_ids if args.ideas == "all" else [x.strip() for x in args.ideas.split(",") if x.strip()]
    si, st = map(int, args.shard.split("/"))
    my_ids = [iid for i, iid in enumerate(selected) if i % st == si]
    print(f"[V2 shard {si}/{st}] device={args.device} ideas={my_ids}", flush=True)

    for iid in my_ids:
        out_path = out_dir / f"{iid}.json"
        if args.skip_existing and out_path.exists():
            print(f"[SKIP] {iid}", flush=True)
            continue
        print(f"[RUN_V2] {iid} ...", flush=True)
        res = run_idea_v2(iid, args)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        if res["status"] == "OK":
            a = res["arenas"]
            lm = a.get("real_lm", {})
            ct = a.get("continual", {})
            rc = a.get("recall8", {})
            st_m = a.get("state_track", {})
            ng = a.get("robust_neg", {})
            an = a.get("order_anagram", {})
            print(
                f"[DONE_V2] {iid:10s} | lm={lm.get('loss')} (er={lm.get('eff_rank')}) | "
                f"forget={ct.get('forgetting_delta')} B={ct.get('b_after_acc')} | "
                f"rec8={rc.get('acc')} | state={st_m.get('acc')} | "
                f"neg={ng.get('clean_acc')}/{ng.get('noisy15_acc')} | anag={an.get('acc')} | {res['total_sec']}s",
                flush=True,
            )
        else:
            print(f"[FAIL_V2] {iid:10s} | {res.get('error')}", flush=True)

if __name__ == "__main__":
    main()
