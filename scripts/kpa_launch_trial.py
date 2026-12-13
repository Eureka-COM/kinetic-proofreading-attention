"""Second-stage launch-parameter tuning for dynamic KPA only."""
import argparse
import json
import hashlib
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

from lab.flash_kpa import DEFAULT_LAUNCH, DEFAULT_TILES, flash_kpa_triton
from lab.tasks_v3 import PublicTokenDataset
from scripts.kpa_gpu_trial import DEVICE, parity, pilot, throughput, timed, write


def candidates():
    yield "legacy", DEFAULT_TILES, DEFAULT_LAUNCH
    for launch in (DEFAULT_LAUNCH, (4, 1, 4, 1), (4, 2, 8, 1), (8, 1, 8, 1),
                   (8, 2, 8, 2), (8, 1, 4, 1)):
        yield "reuse", DEFAULT_TILES, launch
    yield "reuse", (64, 32, 64, 16), (4, 1, 4, 1)
    yield "reuse", (64, 32, 64, 32), (4, 1, 8, 1)


def match_fixed(args, results):
    # Exploratory follow-up, selected after observing pilot results.
    env = json.loads((args.out / "env.json").read_text())
    runs = json.loads((args.out / "pilot.json").read_text())
    for name in ("wt103_train_30m.bin.zst", "wt103_val.bin.zst", "wt103_test.bin.zst"):
        if hashlib.sha256((args.data / name).read_bytes()).hexdigest() != env["sha256"][name]:
            raise ValueError("changed input data")
    val, test = [PublicTokenDataset(args.data / f"wt103_{s}.bin.zst", 256) for s in ("val", "test")]
    results["fixed_control"] = []
    for seed in env["seeds"]:
        by_model = {r["idea"]: r for r in runs if r["seed"] == seed}
        base, target = by_model["KPA-DOT-FIXED"], by_model["KPA-MATCHED"]
        n = max(1, min(round(env["steps"] * target["sec"] / base["sec"]), 2 * env["steps"]))
        train = PublicTokenDataset(args.data / "wt103_train_30m.bin.zst", 256, seed=seed*100+1)
        row = pilot("KPA-DOT-FIXED", None, seed, n, train, val, test)
        if row["shared_sha256"] != base["shared_sha256"]:
            raise ValueError("different initialization")
        results["fixed_control"].append(row)
        print("fixed control", seed, n, row["test"]["ppl"], row["sec"], flush=True)
        write(args.out, "launch", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("gpu_results"))
    parser.add_argument("--match-fixed", action="store_true", help="Run a time-matched SDPA control")
    parser.add_argument("--data", type=Path, default=Path("data_v3"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "launch.json").exists():
        parser.error("use a fresh output path")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(18)
    b, h, t = 8, 12, 512
    def rand(*shape):
        return torch.randn(*shape, device=DEVICE)

    q, k = (rand(b, t, h, 4, 16).permute(0, 2, 3, 1, 4) for _ in range(2))
    v = rand(b, t, h, 64).transpose(1, 2)
    grad = torch.randn_like(v)
    inputs = (q[:, :, 0], k[:, :, 0], q[:, :, 1:], k[:, :, 1:], v,
              rand(1, h, 3, 1, 1), rand(1, h, 3, 1, 1))
    for x in inputs:
        x.requires_grad_(True)

    def step():
        y = flash_kpa_triton(*inputs[:5], F.softplus(inputs[5]) + 1e-3,
                             F.softplus(inputs[6]), variant=r["variant"],
                             tiles=r["tiles"], launch=r["launch"])
        torch.autograd.grad(y, inputs, grad)

    records = []
    results = dict(gpu=torch.cuda.get_device_name(), triton=triton.__version__, candidates=records)
    for variant, tiles, launch in candidates():
        r = dict(variant=variant, tiles=tiles, launch=launch, ms=[])
        records.append(r)
        try:
            r["tf32"] = parity(variant, "tf32", DEVICE, 137, tiles, launch=launch)
            timed(step, 5)
        except (AssertionError, triton.runtime.errors.OutOfResources) as exc:
            r["rejected"] = str(exc)[:250]
        print("tune", variant, tiles, launch, r.get("rejected", "ok"), flush=True)
        write(args.out, "launch", results)

    valid = [r for r in records if "rejected" not in r]
    rng = random.Random(982)
    for _ in range(9):
        rng.shuffle(valid)
        for r in valid:
            r["ms"].append(timed(step, 20))
    for r in valid:
        r["median_ms"] = statistics.median(r["ms"])
    best = min((r for r in valid if r["variant"] == "reuse"), key=lambda r: r["median_ms"])
    results["winner"] = best
    print("winner", best["tiles"], best["launch"], best["median_ms"], flush=True)
    results["ieee"] = parity("reuse", "ieee", DEVICE, 137, best["tiles"], launch=best["launch"])
    results["e2e"] = []
    write(args.out, "launch", results)
    # Repeat in reverse order to check sensitivity to the order of execution.
    for name in ("legacy", "tuned", "tuned", "legacy"):
        cfg = records[0] if name == "legacy" else best
        row = dict(group=name, **throughput("IDEA-104-ISO", cfg))
        print(name, row["tok_s"], flush=True)
        results["e2e"].append(row)
        write(args.out, "launch", results)
    if args.match_fixed:
        match_fixed(args, results)


if __name__ == "__main__":
    main()
