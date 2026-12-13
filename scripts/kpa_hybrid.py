"""Same-time screen for partial-RoPE gated networks containing four full-KPA layers."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.kpa_long import BUFFER, GATE, HOLD, KPA
from scripts.kpa_rope import PART, partial_rope
from scripts.kpa_tuned import data, evaluate
from scripts.summarize_kpa_hybrid import FINAL, HIGH, LOW, METHODS, PILOT, RATES, choose


def reserve(train):
    if train.n_tokens <= HOLD + BUFFER + train.seq_len + 1:
        raise ValueError("insufficient data")
    hold = copy.copy(train)
    hold.tokens = train.tokens[-HOLD:]
    hold.n_tokens = HOLD
    train.tokens = train.tokens[:-(HOLD+BUFFER)]
    train.n_tokens = len(train.tokens)
    return hold


def place(model, kinetic, idea):
    if idea not in METHODS or len(model.blocks) != 12:
        raise ValueError("invalid placement")
    if idea != GATE:
        partial_rope(model)
    layers = list(range(4)) if idea == LOW else list(range(8, 12)) if idea == HIGH else []
    for i in layers:
        block = model.blocks[i]
        a = kinetic.blocks[i].attn
        if not all(torch.equal(getattr(a, k).weight, getattr(block.attn, k).weight)
                   for k in ("qkv", "proj")):
            raise ValueError("different attention initialization")
        a.flash_direct = True
        a.flash_layout = "fp32"
        block.attn = a
    return layers


def make(idea, seed, lr):
    from scripts.kpa_budget import build
    model, opt, row = build(GATE, "125m", 2048, seed, "short", lr)
    row["gate_sha256"] = hashlib.sha256(b"".join(
        b.attn.gate_proj.weight.detach().cpu().numpy().tobytes() for b in model.blocks)).hexdigest()
    other = None
    if idea in (LOW, HIGH):
        other, _, meta = build(KPA, "125m", 2048, seed, "short", lr)
        if meta["shared_sha256"] != row["shared_sha256"]:
            raise ValueError("unpaired KPA")
    layers = place(model, other, idea)
    if layers:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01, betas=(.9, .95))
    row.update(idea=idea, layers=layers, params=sum(p.numel() for p in model.parameters()))
    return model, opt, row


def main():
    from scripts.kpa_budget import DEVICE, rotated, timed, train_seconds, update, write
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_v3"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--seed", type=int, choices=(PILOT, *FINAL), required=True)
    ap.add_argument("--selection", type=Path, default=Path("research/kpa_hybrid/mix8751.json"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed = args.seed
    train, val, _, env = data(args.data)
    hold = reserve(train)
    pilot = seed == PILOT
    if pilot:
        jobs = [(m, lr) for i, lr in enumerate(RATES) for m in rotated(METHODS, 2*i)]
        seconds = 420
    else:
        result = choose(json.loads(args.selection.read_text()))
        if not result["continue"]:
            raise ValueError("screen failed")
        jobs = [(m, result["rates"][m]) for m in rotated([PART, result["winner"], GATE], FINAL.index(seed))]
        seconds = 1500
        env["hold_sha256"] = hashlib.sha256(hold.tokens.tobytes()).hexdigest()
    env.update(seed=seed, train_n=train.n_tokens, seconds=seconds)
    stem = f"mix{seed}"
    path = args.out/f"{stem}.json"
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[])
    if state["env"] != env:
        raise ValueError("mismatched experiment")
    for m, lr in jobs:
        if any(r["idea"] == m and r["lr"] == lr for r in state["runs"]):
            continue
        print("start", seed, m, lr, flush=True)
        model, opt, _ = make(m, seed, .0001)
        timed(lambda: update(model, opt, lambda: train.sample_batch(8, DEVICE), 4), 4)
        del model, opt
        model, opt, row = make(m, seed, lr)
        train.rng = np.random.default_rng(seed*100+1)
        row.update(train_seconds(model, opt, train, lr, seconds))
        row["val"] = evaluate(model, val)
        if not pilot:
            row["hold"] = evaluate(model, hold)
        state["runs"].append(row)
        write(args.out, stem, state)
        print("done", seed, m, row["val"]["ppl"], flush=True)
        del model, opt


if __name__ == "__main__":
    main()
