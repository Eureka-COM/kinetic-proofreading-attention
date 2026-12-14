"""Extend the two strongest local architectures and control their initial output gains."""
import argparse
import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from lab.kpa_triad import Adjacent
from scripts.kpa_triad import build, cooled, decay, fingerprint
from scripts.summarize_kpa_triad import BRANCH, LENGTH, LR, WARM

SEEDS = (1987, 4271, 8179)
MODES = ("kinetic", "gated", "calibrated")
STEPS, COOL = 2500, 312


def order(seed):
    i = SEEDS.index(seed)
    return MODES[i:]+MODES[:i]


def fit_bias(logits, target):
    lo, hi = [torch.full_like(target, x) for x in (-16., 16.)]
    for _ in range(26):
        mid = (lo+hi)*.5
        below = (logits+mid).sigmoid().mean((0, 1)) < target
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return (lo+hi)*.5


@torch.no_grad()
def gains(model, ids, targets=None):
    from lab.flash_kpa import flash_kpa_heads
    from lab.flash_kpa_rope import project_heads
    x = model.tok_emb(ids)
    means = []
    for block in model.blocks:
        a = block.attn
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            if isinstance(a, Adjacent):
                z = block.norm1(x)
                if a.kind == "kinetic":
                    raw = a.qkv(z).view(*ids.shape, 3, a.heads, 64)
                    q, k, v = project_heads(raw, a.cos, a.sin)
                    y = flash_kpa_heads(q, k, torch.ones_like(v), F.softplus(a.g0)+.001, F.softplus(a.g1),
                                        joint=True, read="adjacent", span=64, tiles=(32, 32, 32, 16),
                                        launch=(4, 1, 2, 1))
                    means.append(y[..., 0].float().mean((0, 2)))
                else:
                    gate = a.gate_proj
                    if targets is not None:
                        logits = F.linear(z, gate.weight).float()
                        gate.bias.copy_(fit_bias(logits, targets[len(means)]))
                    means.append(gate(z).float().sigmoid().mean((0, 1)))
            x = block(x)
    return torch.stack(means)


def setup(train, cal, seed, mode, ids, target):
    model, opt, row = build(train, cal, "kinetic" if mode == "kinetic" else "gated", seed)
    local = [b.attn for b in model.blocks if isinstance(b.attn, Adjacent)]
    for a in local:
        a.direct_softmax = mode != "kinetic"
    actual = gains(model, ids, target if mode == "calibrated" else None)
    if mode == "calibrated":
        torch.testing.assert_close(actual, target, rtol=0, atol=.003)
    row.update(mode=mode, gain=actual.tolist())
    if mode != "kinetic":
        row["local_bias"] = [a.gate_proj.bias.detach().tolist() for a in local]
    return model, opt, row


def trial(train, holds, seed, cal, mode, ids, target):
    from run_bench_v3 import set_lr
    from scripts.kpa_budget import DEVICE, timed, update
    from scripts.kpa_context import long_eval

    def step():
        return update(model, opt, lambda: train.sample_batch(2, DEVICE), 1)

    model, opt, _ = setup(train, cal, seed, mode, ids, target)
    timed(step, 5)
    del model, opt
    model, opt, row = setup(train, cal, seed, mode, ids, target)
    row["history"] = []
    torch.cuda.synchronize()
    start, paid = perf_counter(), 0.
    for i in range(1, STEPS+1):
        set_lr(opt, LR*min(1., i/WARM)*decay((i-STEPS+COOL)/COOL))
        loss = step()
        if i % 250 == 0:
            row["history"].append([i, loss.item(), paid+perf_counter()-start])
            print(mode, row["history"][-1], flush=True)
        if i == BRANCH:
            torch.cuda.synchronize()
            paid = perf_counter()-start
            row["branch_rng"] = fingerprint(train)
            row["equal"] = cooled(model, opt, train, holds)
            if fingerprint(train) != row["branch_rng"]:
                raise ValueError("branch contaminated the main sampler")
            torch.cuda.synchronize()
            start = perf_counter()
        if i == row.get("equal", {}).get("steps") and fingerprint(train) != row["equal"]["rng"]:
            raise ValueError("training starts differ")
    torch.cuda.synchronize()
    sec = paid+perf_counter()-start
    row.update(steps=i, sec=sec, tokens=i*16384, tok_s=i*16384/sec, rng=fingerprint(train),
               holds=[long_eval(model, ds) for ds in holds])
    return row


def main():
    import fla
    from scripts.kpa_balanced import split, validate_data
    from scripts.kpa_budget import DEVICE, write
    from scripts.kpa_tuned import data, targets
    from tests.test_flash_adjacent import check_softmax
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("out"))
    args = p.parse_args()
    seed, stem = args.seed, f"extended{args.seed}"
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out/f"{stem}.json").exists():
        raise FileExistsError(stem)
    source, _, _, env = data(args.data)
    short, _, meta = split(source)
    env.update(meta)
    validate_data(env)
    cal = targets(short, seed)
    source.seq_len = LENGTH
    train, holds, long_meta = split(source)
    if long_meta["hold_sha256"] != meta["hold_sha256"] or long_meta["spans"] != meta["spans"]:
        raise ValueError("different hold")
    probe = check_softmax("cuda", LENGTH, torch.bfloat16)
    if not all(0 <= e < .02 for e in probe):
        raise ValueError(probe)
    print("checks", max(probe), flush=True)
    env.update(seed=seed, length=LENGTH, fla=fla.__version__, long_starts=long_meta["valid_starts"], probe=probe)
    sample = copy.copy(train)
    sample.rng = np.random.default_rng(20_000_000+seed)
    ids = sample.sample_batch(2, DEVICE)[0]
    ref, adam, _ = build(train, cal, "kinetic", seed)
    target = gains(ref, ids)
    del ref, adam
    state = dict(env=env, runs=[])
    for mode in order(seed):
        row = trial(train, holds, seed, cal, mode, ids, target)
        state["runs"].append(row)
        write(args.out, stem, state)
        print("done", seed, mode, row["tok_s"], flush=True)


if __name__ == "__main__":
    main()
