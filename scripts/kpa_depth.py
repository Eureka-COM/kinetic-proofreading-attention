"""Longer iso-token training, RoPE controls, matched gate and frozen interventions."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import triton

from lab.kpa_local import norm_response
from lab.tasks_v3 import PublicTokenDataset
from run_bench_v3 import eval_full_split, set_lr
from scripts.kpa_budget import BASE, DEVICE, GATE, build, rotated, schedule, update, write

SEEDS = (73, 401, 8191)
NORM, FULL, LINEAR = "KPA-NORM", "KPA-NORM-FULL", "KPA-TANGENT"
METHODS = (NORM, BASE, LINEAR, GATE, FULL)
STEPS = 2816
LR = .001


@torch.no_grad()
def long_eval(model, dataset):
    """Same targets in the last three quarters of each held-out 2048-token block."""
    model.eval()
    out = {}
    for width in (512, 2048):
        total = torch.zeros(4, device=DEVICE, dtype=torch.float64)
        seen = 0
        for x, y in dataset.iter_eval_batches(2, DEVICE):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x.reshape(-1, width))
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
            total += loss.reshape(-1, 4, 512).double().sum((0, 2))
            seen += y.numel() // 4
        out[str(width)] = dict(n=seen, quarter_nll=(total / seen).tolist())
    return out


@torch.no_grad()
def intervene(model, val, test):
    """Calibrate on validation only. All replacements use the same test windows."""
    model.eval()
    layers = [block.attn for block in model.blocks]
    stats = [dict() for _ in layers]
    samples = [[] for _ in layers]
    signs = [[] for _ in layers]
    def observer(i, m):
        def inspect(gain, q):
            samples[i].append(gain.float())
            x = q[..., 1:, :].square().mean(-1)
            _, grad = norm_response(x, m.count[:, :, :x.size(2)], F.softplus(m.g0)+.001, F.softplus(m.g1))
            signs[i].append((grad > 0).float().mean((0, 1, 2)))
            return gain
        return inspect

    def evaluate(data):
        return eval_full_split(model, data, 8, DEVICE, torch.bfloat16, max_windows=128)

    means = []
    saved = [m.use_fused_gain for m in layers]
    scores = {}
    try:
        for i, m in enumerate(layers):
            m.use_fused_gain = False
            m.gain_transform = observer(i, m)
        evaluate(val)
        for i, m in enumerate(layers):
            g = torch.cat(samples[i])
            means.append(g.mean(0, keepdim=True))
            stats[i] = dict(mean=g.mean().item(), std=g.std().item(),
                            rms_deviation=(g-means[-1]).square().mean().sqrt().item(),
                            above_one=(g > 1).float().mean().item(),
                            positive=torch.stack(signs[i]).mean(0).tolist())
            m.gain_transform = None
        for label, start, stop in (("reference", 0, 0), ("mean", 0, 12), ("shift", 0, 12),
                                   ("early", 0, 4), ("middle", 4, 8), ("late", 8, 12)):
            for i, m in enumerate(layers):
                if not start <= i < stop:
                    m.gain_transform = None
                elif label == "shift":
                    m.gain_transform = lambda g, q: g.roll(1, 0)
                else:
                    m.gain_transform = lambda g, q, j=i: means[j]
            scores[label] = evaluate(test)
    finally:
        for m, flag in zip(layers, saved):
            m.gain_transform = None
            m.use_fused_gain = flag
    return dict(stats=stats, scores=scores)


def train(model, opt, train_data, val, row):
    curve = []
    elapsed = 0.
    for begin, end in zip((0, 512, 1280, 2048), (512, 1280, 2048, STEPS)):
        model.train()
        torch.cuda.synchronize()
        start = perf_counter()
        for step in range(begin + 1, end+1):
            set_lr(opt, LR * schedule(step/STEPS))
            loss = update(model, opt, lambda: train_data.sample_batch(8, DEVICE), 4)
            if step % 256 == 0:
                print(row["idea"], step, round(loss.item(), 4), flush=True)
        torch.cuda.synchronize()
        elapsed += perf_counter() - start
        curve.append(dict(step=end, sec=elapsed,
                          val=eval_full_split(model, val, 8, DEVICE, torch.bfloat16)))
        print("validation", row["idea"], end, curve[-1]["val"]["ppl"], flush=True)
    row.update(curve=curve, steps=STEPS, sec=elapsed, tokens=STEPS*16384, tok_s=STEPS*16384/elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--data", type=Path, default=Path("data_v3"))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    seed = args.seed
    files = {s: args.data / f"wt103_{s}.bin.zst" for s in ("train", "val", "test")}
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               cuda=torch.version.cuda, seed=seed, steps=STEPS, lr=LR,
               sha256={s: hashlib.sha256(f.read_bytes()).hexdigest() for s, f in files.items()})
    args.out.mkdir(exist_ok=True, parents=True)
    stem = f"depth{seed}"
    path = args.out / (stem+".json")
    state = dict(env=env, runs=[])
    if path.exists():
        state = json.loads(path.read_text())
        if state["env"] != env:
            raise ValueError("different environment")
    write(args.out, stem, state)
    train_data, val, test = [PublicTokenDataset(f, 512) for f in files.values()]
    long_test = PublicTokenDataset(files["test"], 2048)

    for idea in rotated(METHODS, 2*SEEDS.index(seed)):
        if any(r["idea"] == idea for r in state["runs"]):
            continue
        print("start", idea, flush=True)
        model, opt, row = build(idea, "125m", 2048, seed, "short", LR)
        if state["runs"] and state["runs"][0]["shared_sha256"] != row["shared_sha256"]:
            raise ValueError("unmatched shared initialization")
        if idea in (NORM, FULL):
            for block in model.blocks:
                block.attn.use_fused_gain = True
        train_data.rng = np.random.default_rng(seed*100+1)
        train(model, opt, train_data, val, row)
        row["test"] = eval_full_split(model, test, 8, DEVICE, torch.bfloat16)
        row["context"] = long_eval(model, long_test)
        if idea in (NORM, FULL):
            row["probe"] = intervene(model, val, test)
        del model, opt
        state["runs"].append(row)
        write(args.out, stem, state)
        print("finished", idea, row["test"]["ppl"], round(row["sec"]), flush=True)
    print("complete", seed, flush=True)


if __name__ == "__main__":
    main()
