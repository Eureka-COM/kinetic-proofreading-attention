"""Per-seed paired RTX trial. Run from the repository root, one process per device."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import triton

from lab.model import ModelConfig, build_model_and_optimizer
from lab.tasks_v3 import PublicTokenDataset
from run_bench_v3 import SCALES, eval_full_split, set_lr, train_lm_steps
from scripts.kpa_gpu_trial import DEVICE, parity, timed, write

KPA = "KPA-MATCHED"
BASE = "BASELINE"
GATE = "ABL-104-GATE"
FIXED = "KPA-DOT-FIXED"
METHODS = (KPA, BASE, FIXED, GATE)
FACTORS = ("KPA-DOT", "KPA-DOT-CONST", FIXED, "KPA-DOT-MASS",
           "KPA-PROOF", "KPA-PROOF-CONST", "KPA-PROOF-FIXED", KPA)
RATES = (.0006, .001, .0015)
# number of query and key rows for the forward, then the two backward kernels
TILES = {"legacy": (64, 64, 64, 32), "first": (64, 64, 64, 32),
         "prior": (64, 32, 64, 16), "narrow": (64, 16, 64, 16),
         "short": (32, 32, 64, 16), "wide": (64, 64, 64, 16)}
SEEDS = (42, 137, 2026)


def config(name):
    return dict(tiles=TILES[name], launch=(4, 2, 4, 2) if name in ("legacy", "first")
                else (4, 1, 4, 1), variant="legacy" if name == "legacy" else "reuse")


def configure(model, idea, name):
    if idea not in (KPA, "KPA-DOT-MASS") and not idea.startswith("KPA-PROOF"):
        return
    c = config(name)
    for block in model.blocks:
        attn = block.attn
        attn.flash_variant = "fixed" if idea.startswith("KPA-PROOF") else c["variant"]
        attn.flash_tiles = c["tiles"]
        attn.flash_launch = c["launch"]


def build(idea, scale, length, seed, name, lr, device=DEVICE):
    sc = dict(SCALES[scale])
    sc.pop("seq_len")
    cfg = ModelConfig(**sc, max_seq_len=length, idea_id=idea)
    torch.manual_seed(seed)
    model, opt = build_model_and_optimizer(cfg, lr)
    if idea == GATE:
        # Extra linear layers consume RNG. Restore all common weights.
        torch.manual_seed(seed)
        ref, _ = build_model_and_optimizer(ModelConfig(**sc, max_seq_len=length), lr)
        missing, extra = model.load_state_dict(ref.state_dict(), strict=False)
        assert not extra and missing and all(".gate_proj." in k for k in missing)
        del ref, _
    shared = hashlib.sha256()
    for k, p in model.named_parameters():
        if ".gate_proj." not in k and not k.endswith((".g0", ".g1")):
            shared.update(p.detach().numpy().tobytes())
    configure(model, idea, name)
    model.to(device)
    assert next(model.parameters()) is opt.param_groups[0]["params"][0]
    return model, opt, dict(idea=idea, seed=seed, lr=lr, params=sum(p.numel() for p in model.parameters()),
                            shared_sha256=shared.hexdigest())


def rotated(rows, i):
    i %= len(rows)
    return rows[i:] + rows[:i]


def update(model, opt, batch, accum):
    opt.zero_grad(set_to_none=True)
    for _ in range(accum):
        x, y = batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        (loss / accum).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def tune(length, seed, names):
    scale = "33m" if length == 256 else "125m"
    model, opt, _ = build(KPA, scale, length, seed, "legacy", .0001)
    accum = 2 if length == 256 else 4
    inputs = torch.randint(50257, (4096 // length, length+1), device=DEVICE)
    def step():
        update(model, opt, lambda: (inputs[:, :-1], inputs[:, 1:]), accum)

    def measure(name, n):
        configure(model, KPA, name)
        return timed(step, n)

    for name in names:
        measure(name, 3)
    ms = {name: [] for name in names}
    for i in range(5):
        for name in rotated(names, i+SEEDS.index(seed)):
            ms[name].append(measure(name, 2))
    winner = min(ms, key=lambda k: median(ms[k]))
    check = []
    for label, name in (("old", "legacy"), ("prior", "prior"), ("new", winner),
                        ("new", winner), ("prior", "prior"), ("old", "legacy")):
        check.append(dict(label=label, name=name, ms=measure(name, 4)))
    return dict(length=length, winner=winner, ms=ms, check=check, tokens=4096*accum)


def schedule(frac):
    return frac / .06 if frac <= .06 else .55 + .45 * math.cos(math.pi * (frac-.06) / .94)


def train_seconds(model, opt, ds, lr, seconds, *, microbatch=8):
    """Stop on the first complete update crossing the deadline. No partial batches."""
    if microbatch not in (8, 32):
        raise ValueError("expected 8 or 32 sequences per microbatch")
    accum = 32 // microbatch
    model.train()
    torch.cuda.synchronize()
    start = perf_counter()
    elapsed = 0.
    history = []
    steps = 0
    while elapsed < seconds:
        # Midpoint approximation from past updates, bounded for the first step.
        half = elapsed / (2 * steps) if steps else .1
        set_lr(opt, lr * schedule(min(1., (elapsed + half) / seconds)))
        loss = update(model, opt, lambda: ds.sample_batch(microbatch, DEVICE), accum)
        torch.cuda.synchronize()
        steps += 1
        elapsed = perf_counter() - start
        if steps % 200 == 0 or elapsed >= seconds:
            history.append([steps, round(elapsed, 4), loss.item()])
            if seconds >= 60:
                print("progress", history[-1], flush=True)
    return dict(steps=steps, tokens=steps * 16384, sec=elapsed, budget=seconds,
                history=history, tok_s=steps * 16384 / elapsed)


def select(rows, idea):
    choices = [r for r in rows if r["idea"] == idea]
    if sorted(r["lr"] for r in choices) != list(RATES):
        raise ValueError("incomplete validation grid")
    return min(choices, key=lambda r: (r["val"]["loss"], r["lr"]))["lr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=SEEDS)
    ap.add_argument("--data", type=Path, default=Path("data_v3"))
    ap.add_argument("--out", type=Path, default=Path("budget"))
    ap.add_argument("--seconds", type=float, default=510.)
    ap.add_argument("--search-seconds", type=float, default=32.)
    ap.add_argument("--factor-steps", type=int, default=500)
    args = ap.parse_args()
    seed = args.seed
    index = SEEDS.index(seed)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"seed{seed}"
    path = args.out / (stem+".json")
    torch.backends.cuda.matmul.allow_tf32 = False
    files = {s: args.data / f"wt103_{s}.bin.zst" for s in ("train", "val", "test", "train_30m")}
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               cuda=torch.version.cuda, seed=seed, seconds=args.seconds, search=args.search_seconds,
               factor_steps=args.factor_steps,
               sha256={s: hashlib.sha256(f.read_bytes()).hexdigest() for s, f in files.items()})
    state = dict(env=env, parity={}, tuning={}, factors=[], search=[], final=[])
    if path.exists():
        state = json.loads(path.read_text())
        if state["env"] != env:
            raise ValueError("resume environment differs")

    def save(*info):
        write(args.out, stem, state)
        print(*info, flush=True)

    for name in TILES:
        if name not in state["parity"]:
            c = config(name)
            state["parity"][name] = {p: parity(c["variant"], p, DEVICE, 137, c["tiles"], launch=c["launch"])
                                     for p in ("ieee", "tf32")}
            save("parity", name)
    if "fixed" not in state["parity"]:
        state["parity"]["fixed"] = {p: parity("fixed", p, DEVICE, 137) for p in ("ieee", "tf32")}
        save("parity", "fixed")

    for length in (256, 512, 2048):
        if str(length) not in state["tuning"]:
            row = tune(length, seed, list(TILES))
            state["tuning"][str(length)] = row
            save("tune", length, row["winner"])

    for length in (256, 512):
        train, val, test = [PublicTokenDataset(files[s], length) for s in
                            ("train_30m" if length == 256 else "train", "val", "test")]
        name = state["tuning"][str(length)]["winner"]

        def run(stage, idea, lr):
            if any(r["idea"] == idea and r["lr"] == lr for r in state[stage]):
                return
            print("start", stage, idea, lr, flush=True)
            train.rng = np.random.default_rng(seed*100+1)
            model, opt, row = build(idea, "33m" if length == 256 else "125m", length, seed,
                                    "first" if idea.startswith("KPA-PROOF") else name, lr)
            if length == 256:
                row.update(train_lm_steps(model, opt, train, args.factor_steps, lr, 16, 2,
                                          DEVICE, torch.bfloat16))
                if row["nan_steps"]:
                    raise ValueError("nonfinite training")
            else:
                row.update(train_seconds(model, opt, train, lr,
                                         args.search_seconds if stage == "search" else args.seconds))
            row["val"] = eval_full_split(model, val, 8, DEVICE, torch.bfloat16)
            if stage != "search":
                row["test"] = eval_full_split(model, test, 8, DEVICE, torch.bfloat16)
            state[stage].append(row)
            save(stage, idea, lr, row["steps"], round(row["sec"], 3), row["val"]["ppl"])

        if length == 256:
            for idea in rotated(FACTORS, index*3):
                run("factors", idea, .0018)
        else:
            # Compile every path and initialize optimizer kernels outside the timer.
            for idea in METHODS:
                model, opt, _ = build(idea, "125m", length, seed, name, .0001)
                timed(lambda: update(model, opt, lambda: train.sample_batch(8, DEVICE), 4), 2)
                del model, opt
            for j, lr in enumerate(rotated(RATES, index)):
                for idea in rotated(METHODS, index+j):
                    run("search", idea, lr)
            for idea in rotated(METHODS, index):
                run("final", idea, select(state["search"], idea))
    save("done", seed)


if __name__ == "__main__":
    main()
