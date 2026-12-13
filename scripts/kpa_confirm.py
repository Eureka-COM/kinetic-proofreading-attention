"""Retrain with the fastest TF32 kernel to check accuracy and speed at 33M."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from lab.tasks_v3 import PublicTokenDataset
from scripts.kpa_gpu_trial import pilot, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("gpu_results"))
    ap.add_argument("--data", type=Path, default=Path("data_v3"))
    args = ap.parse_args()
    if (args.out / "confirm.json").exists():
        ap.error("confirmation already exists")
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = json.loads((args.out / "launch.json").read_text())["winner"]
    env = json.loads((args.out / "env.json").read_text())
    runs = json.loads((args.out / "pilot.json").read_text())
    for name in ("wt103_train_30m.bin.zst", "wt103_val.bin.zst", "wt103_test.bin.zst"):
        if hashlib.sha256((args.data / name).read_bytes()).hexdigest() != env["sha256"][name]:
            raise ValueError("changed input data")
    val, test = [PublicTokenDataset(args.data / f"wt103_{s}.bin.zst", 256) for s in ("val", "test")]
    results = []
    for seed in env["seeds"]:
        base = next(r for r in runs if r["seed"] == seed and r["idea"] == "KPA-MATCHED")
        train = PublicTokenDataset(args.data / "wt103_train_30m.bin.zst", 256, seed=seed*100+1)
        row = pilot("KPA-MATCHED", cfg, seed, base["steps"], train, val, test)
        if row["shared_sha256"] != base["shared_sha256"]:
            raise ValueError("mismatched initialization")
        results.append(row)
        write(args.out, "confirm", results)
        print("confirm", seed, row["test"]["ppl"], row["sec"], flush=True)


if __name__ == "__main__":
    main()
