"""Independent runs with validation-selected rates, timed cosine decay and inference controls."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from scripts.kpa_placement import evaluate as evaluate_context
from scripts.kpa_tuned import (FINAL, FULL, KPA, METHODS, SECONDS, data, evaluate, prepare, targets)
from scripts.summarize_kpa_tuned import grid, select


@torch.no_grad()
def reads(model, hold, kinetic):
    ds = copy.copy(hold)
    ds.seq_len = 2048
    scores = {}
    modes = ["reset", "plain", "window", "first", "fade"]
    if kinetic:
        modes.extend(["den", "both"])
    model.eval()
    for mode in modes:
        if kinetic and mode not in ("reset", "plain"):
            layers = [b.attn for b in model.blocks]
            if any(a.flash_read != "plain" or a.flash_variant is None for a in layers):
                raise ValueError("expected unmodified Flash-KPA")
            try:
                for a in layers:
                    a.flash_read = mode
                scores[mode] = evaluate_context(model, ds, "plain")
            finally:
                for a in layers:
                    a.flash_read = "plain"
        else:
            scores[mode] = evaluate_context(model, ds, mode)
    return scores


def configure(model, kinetic, kernel):
    if kinetic:
        for b in model.blocks:
            b.attn.flash_dot_prec = kernel.get("dot_prec", "tf32")
            b.attn.flash_direct = kernel.get("direct", False)
            b.attn.flash_layout = kernel.get("layout")
            b.attn.flash_joint = kernel.get("joint", False)
            b.attn.flash_variant = kernel["variant"]
            b.attn.flash_tiles = tuple(kernel["tiles"])
            b.attn.flash_launch = tuple(kernel["launch"])


def main():
    from scripts.kpa_budget import DEVICE, rotated, timed, train_seconds, update, write
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_v3"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--grid", type=Path, default=Path("research/kpa_tuned"))
    ap.add_argument("--seed", type=int, required=True, choices=FINAL)
    args = ap.parse_args()
    seed = args.seed
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"wall{seed}"
    path = args.out/f"{stem}.json"
    rates = select(grid(args.grid))["rates"]
    kernel = json.loads((args.grid/"kernel.json").read_text())
    additional = {}
    for tag, name in (("packed", "extra_kernel"), ("combined", "exploratory_kernel")):
        cfg = json.loads((args.grid/f"{name}.json").read_text())
        if cfg is not None:
            additional[tag] = cfg
    train, val, hold, env = data(args.data)
    env.update(seed=seed, rates=rates, seconds=SECONDS, kernel=kernel, additional=additional,
               hold_sha256=hashlib.sha256(hold.tokens.tobytes()).hexdigest())
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[], additional={})
    if state["env"] != env:
        raise ValueError("changed evaluation protocol")

    cal = targets(train, seed)
    def run(idea, cfg):
        print("start", seed, idea, rates[idea], cfg.get("layout"), flush=True)
        kinetic = idea in (KPA, FULL)
        # Compile and initialize on a throwaway model. Rebuild the optimizer,
        # restore shared initialization and reset the training RNG afterwards.
        model, opt, _ = prepare(train, idea, seed, .0001, cal)
        configure(model, kinetic, cfg)
        timed(lambda: update(model, opt, lambda: train.sample_batch(8, DEVICE), 4), 4)
        del model, opt
        model, opt, row = prepare(train, idea, seed, rates[idea], cal)
        configure(model, kinetic, cfg)
        row.update(train_seconds(model, opt, train, rates[idea], SECONDS))
        row["val"] = evaluate(model, val)
        row["hold"] = evaluate(model, hold)
        row["context"] = reads(model, hold, kinetic)
        print("done", seed, idea, row["steps"], row["hold"]["ppl"], flush=True)
        return row

    for idea in rotated(METHODS, 2*FINAL.index(seed)):
        if not any(r["idea"] == idea for r in state["runs"]):
            state["runs"].append(run(idea, kernel))
            write(args.out, stem, state)
    # The primary measurements are complete and archived before these runs.
    for tag, cfg in additional.items():
        if tag not in state["additional"]:
            state["additional"][tag] = dict(run(KPA, cfg), kernel=cfg)
            write(args.out, stem, state)


if __name__ == "__main__":
    main()
