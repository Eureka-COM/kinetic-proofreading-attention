"""Exploratory 33M held-out validation study of fourfold length extension."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lab.kpa_local import local_gain
from lab.model import apply_rope, precompute_rope
from lab.tasks_v3 import PublicTokenDataset
from run_bench_v3 import set_lr
from scripts.summarize_kpa_depth import BASE, NORM, FULL, SEEDS

DEVICE = torch.device("cuda")

METHODS = (NORM, FULL, BASE)
STEPS = 1024
LR = .0018


def controls(idea):
    modes = ("reset", "plain", "interpolate", "window", "anchor")
    return modes if idea == BASE else modes + ("cap", "window_cap")


def read_settings(model, mode, train_length=256):
    """Make one shared read mask, rotation and optional count per condition."""
    cfg = model.cfg
    if mode not in controls(cfg.idea_id):
        raise ValueError(mode)
    device = model.tok_emb.weight.device
    t = train_length if mode == "reset" else cfg.max_seq_len
    d = cfg.d_model // cfg.n_heads
    width = d//4 if cfg.idea_id == NORM else d
    if mode == "interpolate":
        inv = 10000. ** (-torch.arange(0, width, 2, dtype=torch.float32) / width)
        phases = torch.outer(torch.arange(t).float() * (train_length / t), inv)
        c, s = phases.cos(), phases.sin()
    else:
        c, s = precompute_rope(width, t)
    pos = torch.arange(t, device=device)
    count = (pos.float()+1)[None, None, :, None]
    if mode in ("cap", "window_cap"):
        count = count.clamp_max(train_length)
    mask = None
    if mode in ("window", "window_cap", "anchor"):
        dist = pos[:, None] - pos[None, :]
        mask = (dist >= 0) & (dist < train_length - int(mode == "anchor"))
        if mode == "anchor":
            mask[:, 0] = True
    return c.to(device), s.to(device), count, mask


def logits(model, x, settings):
    """Keep all weights and the residual stream fixed in form, changing only the read."""
    c, s, count, mask = settings
    cfg = model.cfg
    b, t = x.shape
    h = cfg.n_heads
    d = cfg.d_model // h
    r = c.size(-1)*2

    def rotate(z):
        first = apply_rope(z[..., :r], c, s)
        return first if r == d else torch.cat([first, z[..., r:]], -1)

    z = model.tok_emb(x)
    for block in model.blocks:
        layer = block.attn
        q, k, v = layer.qkv(block.norm1(z)).view(b, t, 3, h, d).transpose(1, 3).unbind(2)
        q, k = rotate(q), rotate(k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        if cfg.idea_id != BASE:
            split = q.float().unflatten(-1, (4, d//4))
            gain = local_gain(split, None, count, F.softplus(layer.g0)+.001, F.softplus(layer.g1), "norm")
            y = (y*gain).to(y.dtype)
        z = z + layer.proj(y.transpose(1, 2).reshape_as(z))
        z = z + block.ffn(block.norm2(z))
    return model.lm_head(model.norm_f(z))


@torch.no_grad()
def evaluate(model, data, mode):
    model.eval()
    settings = read_settings(model, mode)
    sums = torch.zeros(4, device=DEVICE, dtype=torch.float64)
    seen = 0
    for x, y in data.iter_eval_batches(4, DEVICE):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = logits(model, x.reshape(-1, settings[0].size(0)), settings)
            loss = F.cross_entropy(pred.flatten(0, 1), y.flatten(), reduction="none")
        sums += loss.reshape(-1, 4, 256).double().sum((0, 2))
        seen += y.numel()//4
    return dict(n=seen, quarter_nll=(sums/seen).tolist())


def main():
    import triton
    from scripts.kpa_budget import build, rotated, schedule, update, write

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    files = {s: args.data / f"wt103_{s}.bin.zst" for s in ("train", "val")}
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               cuda=torch.version.cuda, sha256={s: hashlib.sha256(f.read_bytes()).hexdigest()
                                                for s, f in files.items()})
    path = args.out / "context.json"
    result = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[])
    if env != result["env"]:
        raise ValueError("different environment")
    train = PublicTokenDataset(files["train"], 256)
    val = PublicTokenDataset(files["val"], 1024)
    for i, seed in enumerate(SEEDS):
        for idea in rotated(METHODS, i):
            if any(r["seed"] == seed and r["idea"] == idea for r in result["runs"]):
                continue
            print("begin", seed, idea, flush=True)
            model, opt, row = build(idea, "33m", 1024, seed, "short", LR)
            if idea != BASE:
                for block in model.blocks:
                    block.attn.use_fused_gain = True
            train.rng = np.random.default_rng(seed*100+1)
            for step in range(1, STEPS+1):
                set_lr(opt, LR*schedule(step/STEPS))
                update(model, opt, lambda: train.sample_batch(16, DEVICE), 2)
            row.update(steps=STEPS, tokens=STEPS*8192,
                       val={mode: evaluate(model, val, mode) for mode in controls(idea)})
            result["runs"].append(row)
            write(args.out, "context", result)
            print("finished", seed, idea, flush=True)
            del model, opt


if __name__ == "__main__":
    main()
