"""Disjoint donor replication and a retrained local SDPA with KPA row gains."""
import argparse
from pathlib import Path
from time import perf_counter

import fla
import torch

from lab.kpa_triad import Adjacent
from scripts.kpa_balanced import split, validate_data
from scripts.kpa_budget import DEVICE, timed, update, write
from scripts.kpa_context import long_eval
from scripts.kpa_triad import build, decay, distant, fingerprint, intervene
from scripts.kpa_tuned import data, targets
from scripts.summarize_kpa_triad import BRANCH, COOL, LENGTH, LR, WARM
from scripts.summarize_kpa_disjoint import SEEDS, order
from run_bench_v3 import set_lr
from tests.test_flash_adjacent import check_softmax


def setup(train, seed, cal, mode):
    model, opt, row = build(train, cal, "kinetic" if mode == "mass" else mode, seed)
    row.update(mode=mode, donor_offset=8)
    for block in model.blocks:
        a = block.attn
        if isinstance(a, Adjacent):
            a.direct_softmax = mode in ("mass", "gated")
            a.train_mass = mode == "mass"
    return model, opt, row


def trial(train, holds, seed, cal, mode):
    def step():
        return update(model, opt, lambda: train.sample_batch(2, DEVICE), 1)

    model, opt, _ = setup(train, seed, cal, mode)
    timed(step, 5)
    del model, opt
    model, opt, row = setup(train, seed, cal, mode)
    torch.cuda.synchronize()
    start = perf_counter()
    row["history"] = []
    for i in range(1, BRANCH+COOL+1):
        set_lr(opt, LR*min(1., i/WARM)*decay((i-BRANCH)/COOL))
        loss = step()
        if i % 128 == 0:
            row["history"].append([i, loss.item(), perf_counter()-start])
            print(mode, row["history"][-1], flush=True)
    torch.cuda.synchronize()
    sec = perf_counter()-start
    row.update(rng=fingerprint(train), sec=sec, steps=i, tokens=i*16384, tok_s=i*16384/sec,
               holds=[long_eval(model, ds) for ds in holds], distant=distant(model, holds))
    if mode == "kinetic":
        row["replace"] = intervene(model, holds)
    if mode == "mass":
        for block in model.blocks:
            if isinstance(block.attn, Adjacent):
                block.attn.train_mass = False
        row["replace"] = [long_eval(model, ds) for ds in holds]
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = p.parse_args()
    seed, stem = args.seed, f"disjoint{args.seed}"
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
    if long_meta["spans"] != meta["spans"] or long_meta["hold_sha256"] != meta["hold_sha256"]:
        raise ValueError("different hold")
    probe = check_softmax("cuda", 512, torch.bfloat16)
    if not all(0 <= e < .02 for e in probe):
        raise ValueError(probe)
    print("checks", max(probe), flush=True)
    env.update(seed=seed, length=LENGTH, long_starts=long_meta["valid_starts"],
               fla=fla.__version__, probe=probe)
    state = dict(env=env, runs=[])
    for mode in order(seed):
        row = trial(train, holds, seed, cal, mode)
        state["runs"].append(row)
        write(args.out, stem, state)
        print("done", seed, mode, row["tok_s"], flush=True)


if __name__ == "__main__":
    main()
