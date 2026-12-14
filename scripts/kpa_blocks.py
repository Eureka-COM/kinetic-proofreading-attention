"""Frozen tiny byte models. Measure distortion when only a few blocks use exact pairs."""
import argparse
import functools
import json
from pathlib import Path

import torch

from lab.kpa_blocks import attention
from scripts.kpa_factorial import bpb, build, digest, read_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--root", type=Path, default=Path("results_repro/mass"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads((args.root/"protocol.json").read_text())
    lr = json.loads((args.root/"selection.json").read_text())["kpa"]
    val = read_bytes(args.cache/"wt103_val.parquet", 16385+8192)
    if digest(val[:16385]) != cfg["data_sha256_int64"][1] or cfg["length"] != 64:
        raise ValueError("unexpected validation split or checkpoint")
    data = val[16384:]
    result = dict(sha256=digest(data), offset=16384, predictions=data.numel()-1, lr=lr,
                  seeds=cfg["seeds"], rows=[])
    for length, width in ((64, 8), (256, 16)):
        for seed in cfg["seeds"]:
            model = build("kpa", seed)
            model.load_state_dict(torch.load(args.root/f"kpa_{lr}_{seed}.pt",
                                             weights_only=True, map_location="cpu"))
            row = dict(t=length, width=width, seed=seed, params=sum(p.numel() for p in model.parameters()),
                       exact=bpb(model, data, length), variants=[])
            for keep, route, compress in ((0, "recent", True), (1, "recent", False),
                                          (1, "recent", True), (1, "flux", True),
                                          (2, "recent", True), (2, "flux", True)):
                kwargs = dict(width=width, keep=keep, route=route, compress=compress)
                for b in model.blocks:
                    b.attn.forward = functools.partial(attention, b.attn, **kwargs)
                calls = sum(i%width+1+width*min(keep, i//width)
                            +(i//width if compress else 0) for i in range(length))
                row["variants"].append(dict(**kwargs, bpb=bpb(model, data, length),
                                             logical_fraction=2*calls/(length*(length+1))))
            result["rows"].append(row)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
