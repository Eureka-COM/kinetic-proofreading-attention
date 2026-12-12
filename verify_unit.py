#!/usr/bin/env python3
"""Strict unit gatekeeper for Batch 2 clean-9 plugins:
  1. Shape check: [B, T] -> [B, T, V] at both T=32 and production T=128
  2. Strict causal leak check: mutating x[:, T//2:] must NOT change logits[:, :T//2] (max diff < 1e-4)
  3. Forward + backward + gradient finiteness & coverage check
  4. 10-step CPU smoke optimization + activation norm growth check (catches blowup before GPU rental)
"""
import argparse
import sys
import time
import traceback
import torch
import torch.nn.functional as F
from lab.model import ModelConfig, build_model_and_optimizer
from lab.registry import list_idea_ids


def verify_one(idea_id: str, device: str = "cpu", steps: int = 10) -> dict:
    t0 = time.time()
    torch.manual_seed(1234)
    cfg = ModelConfig(
        vocab_size=512,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128,
        idea_id=idea_id,
    )
    res = {"idea_id": idea_id, "ok": False, "error": None}
    try:
        model, opt = build_model_and_optimizer(cfg, lr=8e-4)
        model.to(device).train()
        n_params = sum(p.numel() for p in model.parameters())
        res["params"] = n_params

        # 1. Strict causal leak check (T=32)
        B, T = 2, 32
        x1 = torch.randint(0, cfg.vocab_size, (B, T), device=device)
        x2 = x1.clone()
        mid = T // 2
        x2[:, mid:] = (x2[:, mid:] + 137) % cfg.vocab_size

        model.eval()
        with torch.no_grad():
            o1 = model(x1)
            o2 = model(x2)
        assert o1.shape == (B, T, cfg.vocab_size), f"Bad shape {o1.shape}"
        assert torch.isfinite(o1).all(), "Non-finite forward output"
        leak = (o1[:, :mid] - o2[:, :mid]).abs().max().item()
        res["causal_leak"] = leak
        assert leak < 1e-4, f"CAUSAL LEAK DETECTED: max_diff={leak:.3e}"

        # 2. Production sequence length T=128 forward check
        x128 = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
        with torch.no_grad():
            o128 = model(x128)
        assert o128.shape == (2, 128, cfg.vocab_size), f"Bad T=128 shape {o128.shape}"
        assert torch.isfinite(o128).all(), "Non-finite T=128 forward output"

        # 3. 10-step CPU smoke training + gradient flow + logit norm growth check
        model.train()
        losses = []
        logit_stds = []
        grad_hit = 0
        total_req = sum(1 for p in model.parameters() if p.requires_grad)
        fixed_inp = torch.randint(0, cfg.vocab_size, (B, T), device=device)
        fixed_tgt = torch.randint(0, cfg.vocab_size, (B, T), device=device)
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            logits = model(fixed_inp)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), fixed_tgt.reshape(-1))
            assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"
            loss.backward()
            step_hit = 0
            for name, p in model.named_parameters():
                if p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Non-finite grad in {name} at step {step}")
                    if p.grad.abs().max().item() > 0:
                        step_hit += 1
            grad_hit = max(grad_hit, step_hit)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(round(loss.item(), 3))
            logit_stds.append(round(logits.detach().float().std().item(), 3))

        res["grad_cov"] = f"{grad_hit}/{total_req}"
        assert grad_hit == total_req, f"Incomplete grad coverage: {grad_hit}/{total_req}"
        res["loss_start_end"] = f"{losses[0]}->{losses[-1]}"
        res["logit_std_start_end"] = f"{logit_stds[0]}->{logit_stds[-1]}"
        assert logit_stds[-1] < 50.0, f"Logit blowup detected: {logit_stds[-1]}"
        res["elapsed_s"] = round(time.time() - t0, 2)
        res["ok"] = True
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc(limit=5)
        res["elapsed_s"] = round(time.time() - t0, 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ideas", default="all")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    all_ids = list_idea_ids(include_baseline=True)
    target_ids = all_ids if args.ideas == "all" else [x.strip() for x in args.ideas.split(",") if x.strip()]

    passed = 0
    failed = []
    for iid in target_ids:
        r = verify_one(iid, device=args.device, steps=args.steps)
        if r["ok"]:
            passed += 1
            print(
                f"[PASS] {iid:10s} | params={r['params']:7d} | leak={r['causal_leak']:.1e} | "
                f"grad={r['grad_cov']} | loss={r['loss_start_end']} | std={r['logit_std_start_end']} | {r['elapsed_s']}s"
            )
        else:
            failed.append(r)
            print(f"[FAIL] {iid:10s} | {r['error']}")
            if r.get("traceback"):
                print(r["traceback"])

    print(f"\nSUMMARY: {passed}/{len(target_ids)} PASSED, {len(failed)} FAILED")
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
