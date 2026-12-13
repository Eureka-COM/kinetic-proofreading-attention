"""Compare resetting the context to a bounded sliding read on new test targets."""
import argparse
import json
from pathlib import Path

import torch

from scripts.kpa_factorial import bpb, build, digest, read_bytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    test = read_bytes(args.cache / "wt103_test.parquet", 81921)
    data = test[65536:]
    result = []
    for source, mode in (("route", "full"), ("route", "proof_fixed"), ("mass", "kpa")):
        path = args.root / source
        cfg = json.loads((path / "protocol.json").read_text())
        if cfg["length"] != 64 or digest(test[:65537]) != cfg["data_sha256_int64"][2]:
            raise ValueError("different training protocol or test data")
        lr = json.loads((path / "selection.json").read_text())[mode]
        for seed in cfg["seeds"]:
            model = build(mode, seed)
            model.load_state_dict(torch.load(path / f"{mode}_{lr}_{seed}.pt", weights_only=True))
            short = bpb(model, data, 64)
            long = bpb(model, data, 256)
            for blk in model.blocks:
                blk.attn.window = 64
            sliding = bpb(model, data, 256)
            result.append(dict(mode=mode, seed=seed, lr=lr, reset64=short,
                               reset256=long, sliding64_in_256=sliding))
            print(result[-1], flush=True)
    with args.out.open("x") as f:
        json.dump(dict(test_sha256_int64=digest(data), target_count=len(data)-1,
                       offset=65536, runs=result), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
