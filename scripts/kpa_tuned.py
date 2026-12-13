"""A 125M equal-token learning-rate grid, with two seeds independent of the final trial."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from lab.model import precompute_rope
from lab.tasks_v3 import PublicTokenDataset
from scripts.kpa_long import BASE, BUFFER, GATE, HOLD, KPA, MATCH, TOKENS, calibrate, kinetic_target, split

FULL = "KPA-FULL-ROPE"
METHODS = (KPA, GATE, FULL, MATCH, BASE)
PILOT = (2897, 6029)
FINAL = (859, 3371, 7187)
RATES = (.0006, .001, .0015)
STEPS = 2500
SECONDS = 1500


def partition(train):
    split(train)
    if train.n_tokens <= HOLD + BUFFER + train.seq_len + 1:
        raise ValueError("not enough training data")
    hold = copy.copy(train)
    hold.tokens = train.tokens[-HOLD:]
    hold.n_tokens = HOLD
    train.tokens = train.tokens[:-(HOLD + BUFFER)]
    train.n_tokens = len(train.tokens)
    return hold


def data(root):
    import triton
    torch.backends.cuda.matmul.allow_tf32 = False
    files = {s: root/f"wt103_{s}.bin.zst" for s in ("train", "val")}
    train, val = (PublicTokenDataset(p, 512) for p in files.values())
    hold = partition(train)
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               triton=triton.__version__, cuda=torch.version.cuda, train_n=train.n_tokens,
               sha256={s: hashlib.sha256(f.read_bytes()).hexdigest() for s, f in files.items()})
    return train, val, hold, env


def full_rope(model):
    for block in model.blocks:
        a = block.attn
        width = a.qkv.in_features // a.heads
        c, s = precompute_rope(width, a.cos.size(0))
        a.cos, a.sin = c.to(a.cos), s.to(a.sin)


def targets(train, seed):
    from scripts.kpa_budget import DEVICE, build
    train.rng = np.random.default_rng(10000000 + seed)
    ids = train.sample_batch(2, DEVICE)[0]
    ref, _, info = build(KPA, "125m", 2048, seed, "short", .001)
    return ids, kinetic_target(ref, ids), info["shared_sha256"]


def prepare(train, idea, seed, lr, calibration):
    from scripts.kpa_budget import build
    if idea not in METHODS:
        raise ValueError(idea)
    ids, target, shared = calibration
    model, opt, row = build({FULL: KPA, MATCH: GATE}.get(idea, idea), "125m", 2048, seed, "short", lr)
    if row["shared_sha256"] != shared:
        raise ValueError("unpaired weights")
    if idea == FULL:
        full_rope(model)
    row["idea"] = idea
    if idea in (GATE, MATCH):
        stats = calibrate(model, ids, target if idea == MATCH else None)
        row["bias_range"] = [f(b for layer in stats["bias"] for b in layer) for f in (min, max)]
        row["max_gain_gap"] = (torch.tensor(stats["gain"], device=ids.device)-target).abs().max().item()
        row["gate_sha256"] = hashlib.sha256(b"".join(
            b.attn.gate_proj.weight.detach().cpu().numpy().tobytes() for b in model.blocks)).hexdigest()
    train.rng = np.random.default_rng(seed*100 + 1)
    return model, opt, row


@torch.no_grad()
def evaluate(model, source):
    model.eval()
    total, count = 0., 0
    for x, y in source.iter_eval_batches(8, torch.device("cuda")):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum")
        total += nll.item()
        count += y.numel()
    return dict(loss=total/count, tokens=count, ppl=math.exp(total/count))


def pilot(model, opt, train, lr, steps=STEPS):
    from run_bench_v3 import set_lr
    from scripts.kpa_budget import DEVICE, schedule, update
    model.train()
    torch.cuda.synchronize()
    start = perf_counter()
    for step in range(1, steps+1):
        set_lr(opt, lr*schedule(step/steps))
        loss = update(model, opt, lambda: train.sample_batch(8, DEVICE), 4)
        if step % 250 == 0:
            print("step", step, round(loss.item(), 4), round(perf_counter()-start, 2), flush=True)
    torch.cuda.synchronize()
    return dict(steps=steps, tokens=steps*TOKENS, sec=perf_counter()-start)


def main():
    from scripts.kpa_budget import rotated, write
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, choices=range(len(RATES)), required=True)
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("out"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"grid{args.index}"
    path = args.out/f"{stem}.json"
    train, val, _, env = data(args.data)
    lr = RATES[args.index]
    env.update(index=args.index, lr=lr, steps=STEPS, seeds=list(PILOT))
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[])
    if state["env"] != env:
        raise ValueError("different environment")
    for i, seed in enumerate(PILOT):
        cal = targets(train, seed)
        for idea in rotated(METHODS, 2*args.index+i):
            if any((r["seed"], r["idea"]) == (seed, idea) for r in state["runs"]):
                continue
            print("start", seed, idea, lr, flush=True)
            model, opt, row = prepare(train, idea, seed, lr, cal)
            row.update(pilot(model, opt, train, lr))
            row["val"] = evaluate(model, val)
            state["runs"].append(row)
            write(args.out, stem, state)
            print("val", seed, idea, row["val"]["ppl"], flush=True)
            del model, opt


if __name__ == "__main__":
    main()
