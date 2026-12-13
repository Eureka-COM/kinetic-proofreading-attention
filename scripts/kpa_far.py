"""Matched language modeling and counterfactual associative recall for far reads."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from lab.model import ModelConfig, build_model_and_optimizer
from lab.tasks_v3 import PublicTokenDataset

SEEDS = (223, 1091, 4093)
PROOF, NEAR, MASS, GLOBAL, DOT = METHODS = (
    "KPA-FAR", "KPA-NEAR", "KPA-FAR-MASS", "KPA-GLOBAL", "KPA-FAR-DOT")
STEPS, RECALL_STEPS = 1280, 1200
DEVICE = torch.device("cuda")


def modes(idea):
    return ("native",) if idea in (GLOBAL, NEAR) else ("native", "off", "uniform")


def configure(model, span):
    for block in model.blocks:
        m = block.attn
        m.span = span
        if m.route in ("proof", "mass"):
            m.flash_variant = "reuse"
            m.flash_tiles = (32, 32, 64, 16)
            m.flash_launch = (4, 1, 4, 1)


def intervene(model, mode):
    model.eval()
    for block in model.blocks:
        block.attn.intervention = mode


def recall_batch(n, length, rng, device):
    """One quarter missing. Swap target value with another record, leaving IDs fixed."""
    if n % 4 or length < 64:
        raise ValueError((n, length))
    def ranks(d):
        return torch.rand(n, d, generator=rng, device=device).argsort(1)
    keys, values = ranks(32), ranks(16)[:, :8]
    idx = torch.arange(n, device=device)
    slot = torch.randint(8, (n,), generator=rng, device=device)
    other = (slot+torch.randint(1, 8, (n,), generator=rng, device=device)) % 8
    missing = (idx % 4 == 0)
    x = torch.randint(49, 64, (n, length), generator=rng, device=device)
    x[:, :16:2], x[:, 1:16:2] = keys[:, :8], values+32
    x[:, -1] = keys[idx, torch.where(missing, 8, slot)]
    y = values[idx, slot].masked_fill(missing, 16)
    swap = x.clone()
    swap[idx, 2*slot+1] = values[idx, other]+32
    swap[idx, 2*other+1] = values[idx, slot]+32
    y_swap = values[idx, other].masked_fill(missing, 16)
    return x, y, swap, y_swap


def recall_logits(model, x):
    # Evaluate only the answer position, using the tied embeddings for the 17 labels.
    z = model.tok_emb(x)
    for block in model.blocks:
        z = block(z)
    return F.linear(model.norm_f(z[:, -1]), model.lm_head.weight[32:49])


@torch.no_grad()
def recall_eval(model, seed, length):
    rng = torch.Generator(device=DEVICE).manual_seed(1000000+seed*10+length)
    scores = torch.zeros(5, device=DEVICE, dtype=torch.int64)
    for _ in range(32):
        x, y, swap, target = recall_batch(64, length, rng, DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a, b = recall_logits(model, torch.cat((x, swap))).argmax(-1).chunk(2)
        present = y != 16
        scores += torch.stack(((a.eq(y) & present).sum(), (b.eq(target) & present).sum(),
                               (a.eq(y) & b.eq(target) & present).sum(), (a.ne(b) & present).sum(),
                               (a.eq(16) & ~present).sum()))
    return dict(zip(("correct", "swap_correct", "both", "changed", "missing"), scores.tolist()),
                n_present=1536, n_missing=512)


def synthetic(idea, seed):
    from scripts.kpa_budget import schedule
    from run_bench_v3 import set_lr
    cfg = ModelConfig(vocab_size=64, d_model=128, n_layers=3, n_heads=2, d_ff=256,
                      max_seq_len=256, idea_id=idea)
    torch.manual_seed(seed)
    model, opt = build_model_and_optimizer(cfg)
    shared = hashlib.sha256()
    for k, p in model.named_parameters():
        if not k.endswith((".g0", ".g1")):
            shared.update(p.detach().numpy().tobytes())
    model.to(DEVICE)
    configure(model, 16)
    rng = torch.Generator(device=DEVICE).manual_seed(seed*10+3)
    for step in range(1, RECALL_STEPS+1):
        x, y, _, _ = recall_batch(64, 128, rng, DEVICE)
        set_lr(opt, .002*schedule(step/RECALL_STEPS))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(recall_logits(model, x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    result = dict(steps=RECALL_STEPS, shared_sha256=shared.hexdigest(), eval={})
    for mode in modes(idea):
        intervene(model, mode)
        result["eval"][mode] = {str(t): recall_eval(model, seed, t) for t in (128, 256)}
    return result


@torch.no_grad()
def heldout(model, data, width):
    rows = []
    for x, y in data.iter_eval_batches(4, DEVICE):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x.reshape(-1, width))
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        rows.append(loss.reshape(-1, 4, 256).double().mean(-1))
    losses = torch.cat(rows)
    return dict(quarter_nll=losses.mean(0).tolist(), blocks=losses[:, 1:].mean(1).tolist(),
                ppl=math.exp(losses.mean().item()))


def lm(idea, seed, ds, val, hold):
    from scripts.kpa_budget import build, schedule, update
    from run_bench_v3 import set_lr, eval_full_split
    model, opt, row = build(idea, "33m", 1024, seed, "short", .0018)
    configure(model, 64)
    ds.rng = np.random.default_rng(seed*100+1)
    torch.cuda.synchronize()
    start = perf_counter()
    for step in range(1, STEPS+1):
        set_lr(opt, .0018*schedule(step/STEPS))
        loss = update(model, opt, lambda: ds.sample_batch(16, DEVICE), 2)
        if step % 320 == 0:
            print(seed, idea, step, round(loss.item(), 4), flush=True)
    torch.cuda.synchronize()
    sec = perf_counter()-start
    row.update(sec=sec, steps=STEPS, tokens=8192*STEPS, tok_s=8192*STEPS/sec,
               val=eval_full_split(model, val, 16, DEVICE, torch.bfloat16), eval={})
    for mode in modes(idea):
        intervene(model, mode)
        row["eval"][mode] = {str(t): heldout(model, hold, t) for t in (256, 1024)}
    return row


def main():
    import triton
    from scripts.kpa_budget import rotated, write
    from tests.test_far import parity
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("out"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    files = {s: args.data / f"wt103_{s}.bin.zst" for s in ("train", "val")}
    train = PublicTokenDataset(files["train"], 256)
    val = PublicTokenDataset(files["val"], 256)
    # Hold out a contiguous suffix of the train split plus a guard band before sampling.
    import copy
    hold = copy.copy(train)
    hold.seq_len = 1024
    hold.tokens = train.tokens[-262145:]
    hold.n_tokens = len(hold.tokens)
    train.tokens = train.tokens[:-(262145+4096)]
    train.n_tokens = len(train.tokens)
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               cuda=torch.version.cuda, train_n=train.n_tokens, hold_n=hold.n_tokens,
               hold_sha256=hashlib.sha256(hold.tokens.tobytes()).hexdigest(),
               sha256={s: hashlib.sha256(f.read_bytes()).hexdigest() for s, f in files.items()})
    path = args.out/"far.json"
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[], parity={})
    if env != state["env"]:
        raise ValueError("environment mismatch")
    for route in ("proof", "mass"):
        for prec in ("ieee", "tf32"):
            state["parity"][route+"_"+prec] = parity(route, DEVICE, prec)
    write(args.out, "far", state)
    print("parity passed", flush=True)
    for i, seed in enumerate(SEEDS):
        for idea in rotated(METHODS, i*2):
            if any(r["idea"] == idea and r["seed"] == seed for r in state["runs"]):
                continue
            print("start", seed, idea, flush=True)
            recall = synthetic(idea, seed)
            print("recall", seed, idea, recall["eval"]["native"]["128"]["both"], flush=True)
            row = lm(idea, seed, train, val, hold)
            row["recall"] = recall
            state["runs"].append(row)
            write(args.out, "far", state)
            print("finished", seed, idea, row["val"]["ppl"], round(row["sec"]), flush=True)


if __name__ == "__main__":
    main()
