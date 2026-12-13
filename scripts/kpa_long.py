"""Matched WSD training of full KPA and four controls. One seed per device."""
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

from lab.kpa_controls import pair_terms
from lab.model import apply_rope
from lab.tasks_v3 import PublicTokenDataset

SEEDS = (317, 1543, 4517)
KPA, GATE, MASS, MATCH, BASE = METHODS = (
    "KPA-MATCHED", "ABL-104-GATE", "KPA-DOT-MASS", "GATE-CAL", "BASELINE")
BUDGETS = (2500, 6104, 9766)
SECONDS = (360, 900, 1320)
LR = .001
WARMUP = 200
TOKENS = 16384
HOLD = 262145
BUFFER = 4096


def fork(step):
    return step - round(step * .1)


def multiplier(step, end=None):
    if end is None or step <= fork(end):
        return min(step/WARMUP, 1.)
    if step > end:
        raise ValueError(step)
    return .55 + .45 * math.cos(math.pi * (step-fork(end))/(end-fork(end)))


def split(train):
    """Hold out the penultimate suffix, keeping the earlier FAR suffix unused."""
    stop = len(train.tokens) - HOLD - BUFFER
    start = stop - HOLD
    if start <= BUFFER + 513:
        raise ValueError("train split too small")
    hold = copy.copy(train)
    hold.tokens = train.tokens[start:stop]
    hold.n_tokens = len(hold.tokens)
    train.tokens = train.tokens[:start-BUFFER]
    train.n_tokens = len(train.tokens)
    return hold


@torch.no_grad()
def kinetic_target(model, ids):
    """Headwise mean row masses on calibration examples, before any updates."""
    x = model.tok_emb(ids)
    targets = []
    for block in model.blocks:
        a = block.attn
        z = block.norm1(x)
        q, k, _ = a.qkv(z).view(*ids.shape, 3, a.heads, -1).transpose(1, 3).unbind(2)

        def rotated(t):
            width = 2 * a.cos.size(-1)
            first = apply_rope(t[..., :width], a.cos, a.sin)
            return torch.cat((first, t[..., width:]), -1).unflatten(-1, (4, -1))

        u, load = pair_terms(rotated(q), rotated(k), F.softplus(a.g0)+.001, F.softplus(a.g1))
        targets.append((u.sum(-1)/(1 + load.sum(-1))).mean((0, 2)))
        x = block(x)
    return torch.stack(targets)


@torch.no_grad()
def calibrate(model, ids, target=None):
    """Fit only gate biases to the mean, propagating calibrated hidden states."""
    x = model.tok_emb(ids)
    means, biases = [], []
    for i, block in enumerate(model.blocks):
        gate = block.attn.gate_proj
        logits = F.linear(block.norm1(x), gate.weight)
        if target is not None:
            lo, hi = (torch.full_like(gate.bias, n) for n in (-15., 15.))
            for _ in range(30):
                mid = (lo+hi)*.5
                below = (logits+mid).sigmoid().mean((0, 1)) < target[i]
                lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
            gate.bias.copy_((lo+hi)*.5)
        means.append((logits+gate.bias).sigmoid().mean((0, 1)))
        biases.append(gate.bias.clone())
        x = block(x)
    actual = torch.stack(means)
    if target is not None:
        torch.testing.assert_close(actual, target, rtol=0, atol=2e-6)
    return dict(gain=actual.tolist(), bias=torch.stack(biases).tolist())


def branch(model, opt, train):
    # The optimizer's cloned parameter references must point to the cloned model.
    other, other_opt = copy.deepcopy((model, opt))
    other_train = copy.copy(train)
    other_train.rng = copy.deepcopy(train.rng)
    return other, other_opt, other_train


@torch.no_grad()
def evaluate(model, data):
    from run_bench_v3 import eval_full_split
    return eval_full_split(model, data, 8, torch.device("cuda"), torch.bfloat16)


def train_run(model, opt, train, val, hold, row, save, *, peak_lr=LR):
    from scripts.kpa_budget import update, DEVICE
    from scripts.kpa_depth import long_eval
    from run_bench_v3 import set_lr

    train.rng = np.random.default_rng(row["seed"]*100+1)
    future = iter(SECONDS)
    deadline = next(future)
    row.update(curve=[], wall=[], endpoints=[])
    context = copy.copy(hold)
    context.seq_len = 2048

    def interval(network, optimizer, source, begin, stop, elapsed, end=None):
        nonlocal deadline
        network.train()
        torch.cuda.synchronize()
        before = perf_counter()
        for step in range(begin+1, stop+1):
            set_lr(optimizer, peak_lr*multiplier(step, end))
            loss = update(network, optimizer, lambda: source.sample_batch(8, DEVICE), 4)
            if step % 16 == 0 or step == stop:
                torch.cuda.synchronize()
                now = perf_counter()
                elapsed += now-before
                if step % 256 == 0 or step == stop:
                    print(row["idea"], step, end or "main", round(elapsed, 2), round(loss.item(), 4), flush=True)
                if end is None and elapsed >= deadline:
                    row["wall"].append(dict(budget=deadline, step=step, sec=elapsed,
                                            val=evaluate(network, val)))
                    save()
                    network.train()
                    deadline = next(future, math.inf)
                before = perf_counter()
        return elapsed

    elapsed, last = 0., 0
    for end in BUDGETS:
        start = fork(end)
        for point in [i for i in range(500, start, 500) if i > last] + [start]:
            elapsed = interval(model, opt, train, last, point, elapsed)
            last = point
            row["curve"].append(dict(step=point, sec=elapsed, val=evaluate(model, val)))
            save()
        network, optimizer, source = (branch(model, opt, train) if end != BUDGETS[-1]
                                      else (model, opt, train))
        seconds = interval(network, optimizer, source, start, end, elapsed, end)
        result = dict(step=end, tokens=end*TOKENS, sec=seconds, tok_s=end*TOKENS/seconds,
                      val=evaluate(network, val), hold=evaluate(network, hold),
                      context=long_eval(network, context))
        row["endpoints"].append(result)
        del network, optimizer, source
        save()
        print("endpoint", row["idea"], end, result["val"]["ppl"], flush=True)


def main():
    import triton
    from scripts.kpa_budget import DEVICE, build, rotated, write
    from scripts.kpa_long_profile import profile
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    args = p.parse_args()
    seed = args.seed
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    files = {s: args.data/f"wt103_{s}.bin.zst" for s in ("train", "val")}
    train, val = (PublicTokenDataset(path, 512) for path in files.values())
    hold = split(train)
    env = dict(seed=seed, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               triton=triton.__version__, cuda=torch.version.cuda, train_n=train.n_tokens,
               hold_n=hold.n_tokens, hold_sha256=hashlib.sha256(hold.tokens.tobytes()).hexdigest(),
               sha256={s: hashlib.sha256(f.read_bytes()).hexdigest() for s, f in files.items()},
               lr=LR, warmup=WARMUP, budgets=list(BUDGETS))
    stem = f"long{seed}"
    path = args.out/(stem+".json")
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[])
    if env != state["env"]:
        raise ValueError("different environment")

    def save():
        write(args.out, stem, state)

    if "profile" not in state:
        state["profile"] = profile(seed)
        save()
        print("profile complete", flush=True)
    train.rng = np.random.default_rng(10000000+seed)
    ids = train.sample_batch(2, DEVICE)[0]
    ref, ref_opt, ref_row = build(KPA, "125m", 2048, seed, "short", LR)
    target = kinetic_target(ref, ids)
    state["target"] = target.tolist()
    del ref, ref_opt
    for idea in rotated(METHODS, 2*SEEDS.index(seed)):
        if any(r["idea"] == idea and len(r.get("endpoints", [])) == 3 for r in state["runs"]):
            continue
        state["runs"] = [r for r in state["runs"] if r["idea"] != idea]
        model, opt, row = build(GATE if idea == MATCH else idea, "125m", 2048, seed, "short", LR)
        if ref_row["shared_sha256"] != row["shared_sha256"]:
            raise ValueError("mismatched initialization")
        row["idea"] = idea
        if idea in (MATCH, GATE):
            row["gate"] = calibrate(model, ids, target if idea == MATCH else None)
            row["gate_sha256"] = hashlib.sha256(b"".join(
                b.attn.gate_proj.weight.detach().cpu().numpy().tobytes() for b in model.blocks)).hexdigest()
        state["runs"].append(row)
        print("start", seed, idea, flush=True)
        train_run(model, opt, train, val, hold, row, save)
        del model, opt
    print("complete", seed, flush=True)


if __name__ == "__main__":
    main()
