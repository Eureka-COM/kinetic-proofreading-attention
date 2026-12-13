"""Separate the effect of fusion from the choice of model, after the main trial."""
import argparse
from pathlib import Path
from statistics import median

import numpy as np
import torch

from lab.tasks_v3 import PublicTokenDataset
from run_bench_v3 import eval_full_split
from scripts.kpa_budget import GATE
from scripts.kpa_local_trial import DEVICE, LOCAL, SEEDS, make, timed, train_seconds, update, write


def compare(idea, length):
    model, opt, _ = make(idea, length, 42, .0001)
    inputs = torch.randint(50257, (4096//length, length + 1), device=DEVICE)

    def step():
        update(model, opt, lambda: (inputs[:, :-1], inputs[:, 1:]), 4)

    def measure(fused, steps):
        for block in model.blocks:
            block.attn.use_fused_gain = fused
        return timed(step, steps)

    for use in (True, False):
        measure(use, 4)
    ms = {"fused": [], "eager": []}
    for i in range(6):
        for use in ([False, True] if i % 2 == 0 else [True, False]):
            ms["fused" if use else "eager"].append(measure(use, 3))
    return dict(idea=idea, length=length, ms=ms,
                tok_s={k: 16384000/median(v) for k, v in ms.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--gate", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    if not args.gate:
        for length in (512, 2048):
            for idea in LOCAL:
                r = compare(idea, length)
                rows.append(r)
                print(length, idea, r["tok_s"], flush=True)
                write(args.out, "fusion", rows)
        return

    # Optional non-interleaved fourth control, same schedule as the main trial.
    train, val, test = [PublicTokenDataset(args.data/f"wt103_{s}.bin.zst", 512)
                        for s in ("train", "val", "test")]
    model, opt, _ = make(GATE, 512, 42, .0001)
    timed(lambda: update(model, opt, lambda: train.sample_batch(8, DEVICE), 4), 3)
    del model, opt
    for seed in SEEDS:
        model, opt, row = make(GATE, 512, seed, .001)
        train.rng = np.random.default_rng(seed*100+1)
        row.update(train_seconds(model, opt, train, .001, 210))
        row["val"] = eval_full_split(model, val, 8, DEVICE, torch.bfloat16)
        row["test"] = eval_full_split(model, test, 8, DEVICE, torch.bfloat16)
        rows.append(row)
        write(args.out, "gate", rows)
        print("gate", seed, row["val"]["ppl"], flush=True)
        del model, opt


if __name__ == "__main__":
    main()
