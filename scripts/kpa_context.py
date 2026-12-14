"""8192-token screening of FLA and mixed layers plus a length-512 source-prior control."""
import argparse
import math
from pathlib import Path

import fla
import torch
import torch.nn.functional as F

from scripts.kpa_balanced import split, validate_data
from scripts.kpa_budget import write
from scripts.kpa_fla import check
from scripts.kpa_transport import trial
from scripts.kpa_tuned import data, evaluate, targets
from scripts.summarize_kpa_context import SEEDS, LENGTH, STEPS, order


@torch.no_grad()
def long_eval(model, ds):
    model.eval()
    n = 0
    losses = torch.zeros(4, device='cuda', dtype=torch.float64)
    for x, y in ds.iter_eval_batches(2, torch.device('cuda')):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            per = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction='none')
        losses += per.reshape(x.size(0), 4, -1).sum((0, 2), dtype=torch.float64)
        n += y.numel()
    avg = losses.sum().item()/n
    return dict(tokens=n, loss=avg, ppl=math.exp(avg), quarter=(losses*4/n).tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = p.parse_args()
    seed, stem = args.seed, f"context{args.seed}"
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out/f"{stem}.json").exists():
        raise FileExistsError(stem)
    source, val, _, env = data(args.data)
    short, short_holds, meta = split(source)
    env.update(meta)
    validate_data(env)
    cal = targets(short, seed)
    source.seq_len = LENGTH
    train, holds, long_meta = split(source)
    assert long_meta["hold_sha256"] == meta["hold_sha256"]
    torch.manual_seed(4553)
    env.update(seed=seed, fla=fla.__version__, length=LENGTH, long_starts=long_meta["valid_starts"],
               probe=check())
    print(env["probe"], flush=True)
    if not all(0 <= e < .03 for e in [*env["probe"]["relative_l2"], env["probe"]["split_l2"]]):
        raise ValueError("unexpected error against FP32 or split execution")
    state = dict(env=env, runs=[])
    for mode in order(seed):
        if mode == "prior":
            model, row = trial(short, seed, cal, mode, None)
            row["val"] = evaluate(model, val)
            row["holds"] = [evaluate(model, ds) for ds in short_holds]
            row["length"] = 512
        else:
            model, row = trial(train, seed, cal, mode, None, steps=STEPS)
            row["length"] = LENGTH
            val.seq_len = LENGTH
            row["val"] = long_eval(model, val)
            val.seq_len = 512
            row["holds"] = [long_eval(model, ds) for ds in holds]
            row["reset"] = [evaluate(model, ds) for ds in short_holds]
        state["runs"].append(row)
        write(args.out, stem, state)
        print("done", seed, mode, row["tok_s"], flush=True)
        del model


if __name__ == "__main__":
    main()
