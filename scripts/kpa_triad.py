"""Paired 8192 training with an equal-token branch and a timed main run."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from lab.kpa_triad import Adjacent, LAYERS, install, local_sdpa
from scripts.summarize_kpa_triad import (BRANCH, COOL, LENGTH, LR, SECONDS, SEEDS, WARM, order)


def fingerprint(ds):
    return hashlib.sha256(json.dumps(ds.rng.bit_generator.state, sort_keys=True).encode()).hexdigest()


def decay(frac):
    return .55+.45*math.cos(math.pi*min(1., max(0., frac)))


def build(ds, cal, mode, seed):
    from scripts.kpa_tuned import prepare, GATE
    model, _, row = prepare(ds, GATE, seed, LR, cal)
    install(model, mode, LENGTH)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, betas=(.9, .95))
    row.update(mode=mode, layers=list(LAYERS[mode])*3, params=sum(p.numel() for p in model.parameters()))
    row.pop("idea")
    return model, opt, row


@torch.no_grad()
def intervene(model, holds):
    """Drop the KPA-specific value ranking, retaining the original row sums."""
    from scripts.kpa_context import long_eval
    layers = [block.attn for block in model.blocks if isinstance(block.attn, Adjacent)
              and block.attn.kind == "kinetic"]
    if len(layers) != 6:
        raise ValueError("expected six local KPA layers")
    try:
        for a in layers:
            a.intervention = "mass"
        return [long_eval(model, ds) for ds in holds]
    finally:
        for a in layers:
            a.intervention = None


def swap_history(x, donor, keep=1024):
    if x.shape != donor.shape or not 0 < keep < x.size(1):
        raise ValueError("a pair with a nonempty prefix is required")
    return torch.cat((donor[:, :-keep], x[:, -keep:]), dim=1)


@torch.no_grad()
def distant(model, holds):
    """Only the last 512 targets. Preserve at least 512 recent inputs and all positions."""
    model.eval()
    rows = []
    if len(holds) != 16:
        raise ValueError("the donor map requires 16 disjoint spans")
    for index, ds in enumerate(holds):
        donor = holds[(index+8) % 16]
        losses = torch.zeros(2, device="cuda", dtype=torch.float64)
        n = 0
        source = ds.iter_eval_batches(2, torch.device("cuda"))
        replacement = donor.iter_eval_batches(2, torch.device("cuda"))
        for (x, y), (other, _) in zip(source, replacement, strict=True):
            for j, inputs in enumerate((x, swap_history(x, other))):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model(inputs)[:, -512:].flatten(0, 1)
                    losses[j] += F.cross_entropy(z, y[:, -512:].flatten(), reduction="sum")
            n += y.size(0)*512
        original, swapped = (losses/n).tolist()
        rows.append(dict(original=original, swapped=swapped, tokens=n))
    return rows


def cooled(model, opt, ds, holds, *, peak_lr=LR):
    from scripts.kpa_budget import DEVICE, update
    from scripts.kpa_context import long_eval
    from run_bench_v3 import set_lr
    branch, adam = copy.deepcopy((model, opt))
    if next(branch.parameters()) is not adam.param_groups[0]["params"][0]:
        raise ValueError("detached optimizer")
    source = copy.copy(ds)
    source.rng = copy.deepcopy(ds.rng)
    for i in range(1, COOL+1):
        set_lr(adam, peak_lr*decay(i/COOL))
        update(branch, adam, lambda: source.sample_batch(2, DEVICE), 1)
    return dict(steps=BRANCH+COOL, rng=fingerprint(source),
                holds=[long_eval(branch, d) for d in holds])


def trial(ds, cal, mode, seed, holds, resets, val):
    from scripts.kpa_budget import DEVICE, timed, update
    from scripts.kpa_context import long_eval
    from scripts.kpa_tuned import evaluate
    from run_bench_v3 import set_lr

    def step():
        return update(model, opt, lambda: ds.sample_batch(2, DEVICE), 1)

    model, opt, _ = build(ds, cal, mode, seed)
    timed(step, 5)
    del model, opt
    model, opt, row = build(ds, cal, mode, seed)
    elapsed, paid, steps = 0., 0., 0
    row["history"] = []
    torch.cuda.synchronize()
    start = perf_counter()
    while elapsed < SECONDS:
        mid = elapsed + (elapsed/(2*steps) if steps else .09)
        factor = min(1., (steps+1)/WARM)*decay((mid/SECONDS-.875)/.125)
        set_lr(opt, LR*factor)
        loss = step()
        torch.cuda.synchronize()
        steps += 1
        elapsed = paid + (perf_counter()-start)
        if steps % 200 == 0 or elapsed >= SECONDS:
            row["history"].append([steps, elapsed, loss.item()])
            print(mode, row["history"][-1], flush=True)
        if steps == BRANCH:
            if elapsed >= .875*SECONDS:
                raise RuntimeError("branch would overlap timed cooldown")
            row["branch_sec"] = paid = elapsed
            row["branch_rng"] = fingerprint(ds)
            row["equal"] = cooled(model, opt, ds, holds)
            if row["branch_rng"] != fingerprint(ds):
                raise ValueError("branch changed main stream")
            torch.cuda.synchronize()
            start = perf_counter()
        if steps == BRANCH+COOL:
            if row["equal"]["rng"] != fingerprint(ds):
                raise ValueError("unpaired training starts")
    if steps < BRANCH+COOL:
        raise RuntimeError("incomplete time budget")
    row.update(steps=steps, sec=elapsed, donor_offset=8, tokens=steps*16384, tok_s=steps*16384/elapsed,
               rng=fingerprint(ds), val=long_eval(model, val), holds=[long_eval(model, d) for d in holds],
               reset=[evaluate(model, d) for d in resets], distant=distant(model, holds))
    if mode == "kinetic":
        row["mass"] = intervene(model, holds)
    return row


def check_local():
    xs = [torch.randn(2, 3, 384, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
          for _ in range(3)]
    y = local_sdpa(*xs)
    values = [x.detach().float().requires_grad_() for x in xs]
    i = torch.arange(384, device="cuda")
    mask = (i[:, None] >= i) & (i[:, None]//64-i//64 <= 1)
    ref = F.scaled_dot_product_attention(*values, attn_mask=mask)
    dy = torch.randn_like(y)
    a = torch.autograd.grad(y, xs, dy)
    b = torch.autograd.grad(ref, values, dy.float())
    return [((f.float()-r).norm()/r.norm()).item() for f, r in zip((y, *a), (ref, *b))]


def main():
    import fla
    from scripts.kpa_balanced import split, validate_data
    from scripts.kpa_budget import write
    from scripts.kpa_fla import check
    from scripts.kpa_tuned import data, targets
    from tests.test_adjacent import errors
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = p.parse_args()
    seed, stem = args.seed, f"triad{args.seed}"
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out/f"{stem}.json").exists():
        raise FileExistsError(stem)
    source, val, _, env = data(args.data)
    short, resets, meta = split(source)
    env.update(meta)
    validate_data(env)
    cal = targets(short, seed)
    source.seq_len = val.seq_len = LENGTH
    train, holds, long_meta = split(source)
    assert long_meta["hold_sha256"] == meta["hold_sha256"]
    torch.manual_seed(4553)
    probe = check()
    local = check_local()
    kinetic = errors("cuda", 513, 64, torch.bfloat16)
    env.update(seed=seed, length=LENGTH, seconds=SECONDS, fla=fla.__version__,
               long_starts=long_meta["valid_starts"], probe=probe, local=local, kinetic=kinetic)
    print("checks", max(local), max(kinetic), flush=True)
    if not all(0 <= e < .03 for e in [*local, *kinetic, *probe["relative_l2"], probe["split_l2"]]):
        raise ValueError("numerical mismatch")
    state = dict(env=env, runs=[])
    for mode in order(seed):
        row = trial(train, cal, mode, seed, holds, resets, val)
        state["runs"].append(row)
        write(args.out, stem, state)
        print("done", seed, mode, row["tok_s"], flush=True)


if __name__ == "__main__":
    main()
