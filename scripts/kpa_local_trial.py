"""Compare linear-work kinetic gains, then time the validation winner at 125M."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from torch.nn import functional as F
import triton

from lab.kpa_controls import pair_terms
from lab.kpa_local import local_gain
from lab.model import apply_rope
from lab.tasks_v3 import PublicTokenDataset
from run_bench_v3 import eval_full_split, train_lm_steps
from scripts.kpa_budget import BASE, DEVICE, FIXED, KPA, SEEDS, build, rotated, timed, train_seconds, update, write
from tests.test_local_gain import parity

LOCAL = ("KPA-SELF", "KPA-NORM")
MEAN = "KPA-MEAN"
MASS = "KPA-DOT-MASS"
SMALL = (BASE, FIXED, MASS, KPA, *LOCAL, MEAN)
SPEED = (BASE, KPA, *LOCAL, MEAN)


def make(idea, length, seed, lr):
    scale = "33m" if length == 256 else "125m"
    model, opt, row = build(idea, scale, length, seed, "short", lr)
    if idea in LOCAL:
        for block in model.blocks:
            block.attn.use_fused_gain = True
    return model, opt, row


def throughput(idea, length):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, opt, _ = make(idea, length, 42, .0001)
    z = torch.randint(50257, (4096 // length, length+1), device=DEVICE)
    def step():
        update(model, opt, lambda: (z[:, :-1], z[:, 1:]), 4)
    timed(step, 4)
    ms = [timed(step, 3) for _ in range(5)]
    return dict(idea=idea, length=length, ms=ms, tok_s=16384000 / median(ms),
                peak_mb=torch.cuda.max_memory_allocated() / 1e6)


@torch.no_grad()
def probe(model, val):
    """Evaluate approximation on the same hidden states from a trained KPA."""
    rows = []
    def capture(layer, inputs):
        x, = inputs
        b, t, _ = x.shape
        q, k, _ = layer.qkv(x).view(b, t, 3, layer.heads, -1).transpose(1, 3).unbind(2)
        def split(z):
            rot = apply_rope(z[..., :16], layer.cos, layer.sin)
            return torch.cat((rot, z[..., 16:]), -1).unflatten(-1, (4, 16)).float()
        q, k = split(q), split(k)
        with torch.autocast("cuda", enabled=False):
            g0, g1 = F.softplus(layer.g0)+.001, F.softplus(layer.g1)
            count = layer.count[:, :, :t]
            u, load = pair_terms(q, k, g0, g1)
            exact = u.sum(-1, keepdim=True)/(1+load.sum(-1, keepdim=True))
            estimates = {mode: local_gain(q, k, count, g0, g1, mode)
                         for mode in ("self", "norm", "mean")}
            # Best constant for each head and position on this very batch.
            estimates["oracle_position"] = exact.mean(dim=0, keepdim=True).expand_as(exact)
            rows.append(dict(avg=exact.mean().item(), rms=exact.square().mean().sqrt().item(),
                             mse={m: (g-exact).square().mean().item() for m, g in estimates.items()}))
    model.eval()
    handles = [block.attn.register_forward_pre_hook(capture) for block in model.blocks]
    try:
        x, _ = next(val.iter_eval_batches(16, DEVICE))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    finally:
        for handle in handles:
            handle.remove()
    return rows


def select(state):
    # Only validation enters the choice between the two fused proposals.
    return min(LOCAL, key=lambda m: mean(r["val"]["loss"] for r in state["small"] if r["idea"] == m))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data_v3"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--seconds", type=int, default=210)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    files = {s: args.data / f"wt103_{s}.bin.zst" for s in ("train", "val", "test", "train_30m")}
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               cuda=torch.version.cuda, seconds=args.seconds,
               sha256={s: hashlib.sha256(f.read_bytes()).hexdigest() for s, f in files.items()})
    state = dict(env=env, parity={}, speed=[], small=[], final=[])
    path = args.out / "local.json"
    if path.exists():
        state = json.loads(path.read_text())
        if state["env"] != env:
            raise ValueError("different environment")
    def save(*info):
        write(args.out, "local", state)
        print(*info, flush=True)

    for mode in ("norm", "self"):
        for dtype in (torch.float32, torch.bfloat16):
            errors = parity(mode, DEVICE, dtype)
            state["parity"][mode+"_"+str(dtype)] = errors
            save("parity", mode, str(dtype), max(errors.values()))
    for length in (512, 2048):
        for direction, methods in (("forward", SPEED), ("reverse", SPEED[::-1])):
            for idea in methods:
                if any((r["length"], r["direction"], r["idea"]) == (length, direction, idea)
                       for r in state["speed"]):
                    continue
                row = throughput(idea, length)
                state["speed"].append(dict(direction=direction, **row))
                save("speed", length, direction, idea, round(row["tok_s"]))

    for stage, length, lr in (("small", 256, .0018), ("final", 512, .001)):
        train, val, test = [PublicTokenDataset(files[s], length) for s in
                            ("train_30m" if stage == "small" else "train", "val", "test")]
        methods = SMALL
        if stage == "final":
            state["winner"] = select(state)
            save("selected", state["winner"])
            methods = (BASE, KPA, state["winner"])
            for idea in methods:
                model, opt, _ = make(idea, length, 42, .0001)
                timed(lambda: update(model, opt, lambda: train.sample_batch(8, DEVICE), 4), 3)
                del model, opt
        for i, seed in enumerate(SEEDS):
            for idea in rotated(methods, i*(2 if stage == "small" else 1)):
                if any((r["seed"], r["idea"]) == (seed, idea) for r in state[stage]):
                    continue
                print("start", stage, seed, idea, flush=True)
                model, opt, row = make(idea, length, seed, lr)
                train.rng = np.random.default_rng(seed*100+1)
                if stage == "small":
                    row.update(train_lm_steps(model, opt, train, 500, lr, 16, 2, DEVICE, torch.bfloat16))
                    if row["nan_steps"]:
                        raise ValueError("incomplete training")
                    if idea == KPA:
                        row["probe"] = probe(model, val)
                else:
                    row.update(train_seconds(model, opt, train, lr, args.seconds))
                row["val"] = eval_full_split(model, val, 8, DEVICE, torch.bfloat16)
                row["test"] = eval_full_split(model, test, 8, DEVICE, torch.bfloat16)
                del model, opt
                state[stage].append(row)
                save(stage, seed, idea, row["steps"], row["val"]["ppl"])
    save("complete")


if __name__ == "__main__":
    main()
