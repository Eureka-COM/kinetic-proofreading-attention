"""Paired kernel screening, full training-step timing and a 33M BPE pilot."""
import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

from lab.flash_kpa import DEFAULT_TILES, flash_kpa_triton
from lab.model import ModelConfig, build_model_and_optimizer
from lab.tasks_v3 import PublicTokenDataset
from run_bench_v3 import SCALES, eval_full_split, train_lm_steps
from tests.test_flash_variants import parity


TILES = [DEFAULT_TILES, (64, 32, 32, 32), (32, 64, 32, 64), (32, 32, 32, 32),
         (64, 64, 64, 64)]
DEVICE = torch.device("cuda")


def write(out, name, obj):
    data = json.dumps(obj, indent=2, allow_nan=False)
    tmp = out / (name + ".tmp")
    tmp.write_text(data + "\n")
    tmp.replace(out / (name + ".json"))


def timed(step, n):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / n


def screen(out):
    torch.manual_seed(18)
    b, h, t = 8, 12, 512
    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, requires_grad=True)

    q, k = (rand(b, t, h, 4, 16).permute(0, 2, 3, 1, 4).detach() for _ in range(2))
    v = rand(b, t, h, 64).transpose(1, 2).detach()
    grad = torch.randn_like(v)
    tensors = (q[:, :, 0], k[:, :, 0], q[:, :, 1:], k[:, :, 1:], v,
               rand(1, h, 3, 1, 1), rand(1, h, 3, 1, 1))
    for x in tensors:
        x.requires_grad_(True)

    def step():
        y = flash_kpa_triton(*tensors[:5], F.softplus(tensors[5]) + 1e-3,
                             F.softplus(tensors[6]), variant=var, tiles=tiles)
        torch.autograd.grad(y, tensors, grad)

    records = []
    for var in ("legacy", "packed", "reuse", "fixed"):
        for tiles in (TILES[:1] if var in ("legacy", "packed") else TILES):
            r = dict(variant=var, tiles=tiles, ms=[])
            records.append(r)
            try:
                for prec in ("ieee", "tf32"):
                    r[prec] = parity(var, prec, DEVICE, 137, tiles)
                timed(step, 4)
            except (AssertionError, triton.runtime.errors.OutOfResources) as exc:
                r["rejected"] = str(exc)[:250]
            print("screen", var, tiles, r.get("rejected", "ok"), flush=True)
            write(out, "screen", records)
    valid = [r for r in records if "rejected" not in r]
    rng = random.Random(100)
    for _ in range(7):
        rng.shuffle(valid)
        for r in valid:
            var, tiles = r["variant"], r["tiles"]
            r["ms"].append(timed(step, 20))
    for r in valid:
        r["median_ms"] = statistics.median(r["ms"])
    write(out, "screen", records)
    return {group: min((r for r in valid if r["variant"] in variants),
                       key=lambda r: r["median_ms"])
            for group, variants in [("legacy", ("legacy",)), ("dynamic", ("packed", "reuse")),
                                    ("fixed", ("fixed",))]}


def model_for(idea, scale, seed, lr, config):
    torch.manual_seed(seed)
    sc = dict(SCALES[scale])
    sc["max_seq_len"] = sc.pop("seq_len")
    model, opt = build_model_and_optimizer(ModelConfig(**sc, idea_id=idea), lr=lr)
    if config:
        for layer in model.blocks:
            layer.attn.flash_variant = config["variant"]
            layer.attn.flash_tiles = tuple(config["tiles"])
            layer.attn.flash_launch = tuple(config.get("launch", (4, 2, 4, 2)))
    return model.to(DEVICE), opt


def throughput(idea, config):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, opt = model_for(idea, "125m", 42, .0015, config)
    torch.manual_seed(702)
    x = torch.randint(50257, (8, 512), device=DEVICE)
    target = torch.randint(50257, (8, 512), device=DEVICE)

    def step():
        opt.zero_grad(set_to_none=True)
        for _ in range(4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).flatten(0, 1), target.flatten())
            (loss / 4).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()

    timed(step, 4)
    ms = [timed(step, 4) for _ in range(5)]
    return dict(idea=idea, ms=ms, tok_s=16384000 / statistics.median(ms),
                peak_mb=torch.cuda.max_memory_allocated() / 1e6)


def pilot(idea, config, seed, steps, train, val, test):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    lr = .0018
    model, opt = model_for(idea, "33m", seed, lr, config)
    # Reuse the same initial QKV/FFN tensors and sampler stream across variants.
    common = hashlib.sha256()
    for key, p in model.named_parameters():
        if not key.endswith(("gate_w", "gate_b", ".g0", ".g1")):
            common.update(p.detach().cpu().numpy().tobytes())
    stats = train_lm_steps(model, opt, train, steps, lr, 16, 2, DEVICE, torch.bfloat16)
    if stats["nan_steps"] or stats["tokens"] != steps * 8192:
        raise ValueError("incomplete training")
    metrics = {split: eval_full_split(model, ds, 16, DEVICE, torch.bfloat16)
               for split, ds in (("validation", val), ("test", test))}
    return dict(idea=idea, seed=seed, lr=lr, shared_sha256=common.hexdigest(),
                params=sum(p.numel() for p in model.parameters()), **stats, **metrics)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("gpu_results"))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--skip-time-match", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    write(args.out, "env", dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
          triton=triton.__version__, cuda=torch.version.cuda, steps=args.steps, seeds=args.seeds,
          sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                  for f in args.data.glob("wt103*.bin.zst")}))
    best = screen(args.out)
    write(args.out, "selected", best)
    runs = []
    for group, idea in [("sdpa", "BASELINE"), ("legacy", "IDEA-104-ISO"),
                        ("dynamic", "IDEA-104-ISO"), ("fixed", "KPA-PROOF-FIXED")]:
        row = dict(group=group, **throughput(idea, best.get(group)))
        runs.append(row)
        print("125m", group, round(row["tok_s"]), flush=True)
        write(args.out, "throughput", runs)
    if not args.steps:
        return
    val, test = [PublicTokenDataset(args.data / f"wt103_{s}.bin.zst", 256) for s in ("val", "test")]
    methods = [("BASELINE", None), ("KPA-MATCHED", best["dynamic"]),
               ("KPA-PROOF-FIXED", best["fixed"]), ("KPA-DOT-FIXED", None), ("KPA-GATE", None)]
    runs = []
    for i, seed in enumerate(args.seeds):
        for idea, cfg in methods[i:] + methods[:i]:
            train = PublicTokenDataset(args.data / "wt103_train_30m.bin.zst", 256, seed=seed*100+1)
            r = pilot(idea, cfg, seed, args.steps, train, val, test)
            runs.append(r)
            write(args.out, "pilot", runs)
            print("33m", idea, seed, r["test"]["ppl"], r["sec"], flush=True)
        if len({r["shared_sha256"] for r in runs if r["seed"] == seed}) != 1:
            raise ValueError("unmatched common initialization")
    if not args.skip_time_match:
        # Only use measured training times to set the new schedules. No evaluation
        # values enter the budget rule. Keep the reruns nested in their control row.
        for seed in args.seeds:
            matched = {r["idea"]: r for r in runs if r["seed"] == seed}
            target = matched["KPA-MATCHED"]["sec"]
            for idea in ("BASELINE", "KPA-GATE"):
                control = matched[idea]
                n = round(args.steps * target / control["sec"])
                n = max(1, min(n, 2 * args.steps))
                train = PublicTokenDataset(args.data / "wt103_train_30m.bin.zst", 256, seed=seed*100+1)
                trial = pilot(idea, None, seed, n, train, val, test)
                control["time_match"] = trial
                write(args.out, "pilot", runs)
                print("time", idea, seed, n, trial["test"]["ppl"], trial["sec"], flush=True)


if __name__ == "__main__":
    main()
