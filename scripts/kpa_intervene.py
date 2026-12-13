"""Frozen-checkpoint interventions. Fit position-only gains on validation inputs."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from lab.kpa_controls import mean_gain, pair_terms
from lab.model import apply_rope
from scripts.kpa_factorial import build, read_bytes, digest

INTERVENTIONS = ("original", "unit", "clip", "position", "mean", "dot_mass",
                 "uniform", "zero", "dot_recent4", "dot_recent16")


@torch.no_grad()
def inspect_layer(layer, x, recent=None):
    b, t, width = x.shape
    q, k, v = layer.qkv(x).view(b, t, 3, layer.heads, -1).transpose(1, 3).unbind(2)
    def rotate(z):
        d = z.size(-1) // 4
        first = apply_rope(z[..., :d], layer.cos, layer.sin)
        return torch.cat((first, z[..., d:]), -1).unflatten(-1, (4, -1))
    q, k = rotate(q), rotate(k)
    g0, g1 = F.softplus(layer.g0) + 1e-3, F.softplus(layer.g1)
    u, load = pair_terms(q, k, g0, g1)
    mass = u.sum(-1, keepdim=True)
    gain = mass / (1 + load.sum(-1, keepdim=True))
    approx = mean_gain(q, k, layer.count[:, :, :t], g0, g1)
    if not (mass > 1e-30).all():
        raise ValueError("degenerate normalized row")
    route = (u / mass) @ v
    dot = F.scaled_dot_product_attention(q.flatten(-2), k.flatten(-2), v, is_causal=True)
    if recent:
        # Use a window to estimate the mean flux and mean load of all keys.
        count = layer.count[:, :, :t]
        scale = count / count.clamp_max(recent)
        def estimate(a):
            return (a - a.tril(-recent)).sum(-1, keepdim=True) * scale
        gain = estimate(u) / (1 + estimate(load))
    return gain, approx, route, dot, v


@torch.no_grad()
def evaluate(model, data, mode, calibration=None):
    xs = data[:-1].view(-1, 64)
    ys = data[1:].view(-1, 64)
    stats = [[] for _ in model.blocks]
    total = 0.
    for x, y in zip(xs.split(16), ys.split(16)):
        z = model.tok_emb(x)
        for i, blk in enumerate(model.blocks):
            layer = blk.attn
            recent = {"dot_recent4": 4, "dot_recent16": 16}.get(mode)
            gain, approx, route, dot, v = inspect_layer(layer, blk.norm1(z), recent)
            if mode == "original":
                stats[i].append(torch.cat((gain, approx), dim=-1))
            elif mode == "unit":
                gain = torch.ones_like(gain)
            elif mode == "clip":
                gain = gain.clamp_max(1)
            elif mode == "position":
                gain = calibration[i]
            elif mode == "mean":
                gain = approx
            elif mode == "uniform":
                route = v.cumsum(2) / layer.count[:, :, :x.size(1)]
            elif mode == "zero":
                gain = torch.zeros_like(gain)
            elif mode == "dot_mass" or recent:
                route = dot
            else:
                raise ValueError(mode)
            z = z + layer.proj((gain * route).transpose(1, 2).reshape(z.shape))
            z = z + blk.ffn(blk.norm2(z))
        logits = model.lm_head(model.norm_f(z))
        if mode == "original":
            torch.testing.assert_close(logits, model(x), atol=3e-5, rtol=3e-5)
        total += F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum").item()
    return total / xs.numel() / math.log(2), [torch.cat(parts) for parts in stats if parts]


def summarize(measures, profile):
    gain, approx = measures.split(1, dim=-1)
    return dict(mean=gain.mean().item(), sd=gain.std().item(), max=gain.max().item(),
                p_above_one=(gain > 1).float().mean().item(),
                position_mae=(gain-profile).abs().mean().item(),
                mean_mae=(gain-approx).abs().mean().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--offset", type=int, default=16384)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((args.source / "protocol.json").read_text())
    val = read_bytes(args.cache / "wt103_val.parquet", 16385)
    test = read_bytes(args.cache / "wt103_test.parquet", 65537)
    if [digest(val), digest(test)] != protocol["data_sha256_int64"][1:]:
        raise ValueError("different evaluation data")
    if not 0 <= args.offset <= len(test) - 16385:
        raise ValueError("invalid test offset")
    runs = json.loads((args.source / "runs.json").read_text())
    selected = [r for r in runs if r["mode"] == "kpa"]
    if len(selected) != len(protocol["seeds"]) * len(protocol["lrs"]):
        raise ValueError("incomplete KPA grid")
    lr = min(protocol["lrs"], key=lambda v: sum(r["val_bpb"] for r in selected if r["lr"] == v))
    result = []
    for seed in protocol["seeds"]:
        model = build("kpa", seed).eval()
        model.load_state_dict(torch.load(args.source / f"kpa_{lr}_{seed}.pt", weights_only=True))
        _, calibration = evaluate(model, val, "original")
        profile = [z[..., :1].mean(0, keepdim=True) for z in calibration]
        scores = {}
        for mode in INTERVENTIONS:
            scores[mode], stats = evaluate(model, test[args.offset:args.offset+16385], mode, profile)
            if mode == "original":
                layers = [summarize(z, p) for z, p in zip(stats, profile)]
        print(seed, scores, flush=True)
        result.append(dict(seed=seed, lr=lr, test_bytes=16384, offset=args.offset, bpb=scores, layers=layers))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
