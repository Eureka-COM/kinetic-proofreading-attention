"""Train matched attention controls on UTF-8 bytes of WikiText-103."""
import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from lab.kpa_controls import MODES, ControlledAttention
from lab.model import ModelConfig, NovelLabLM
from lab.registry import PluginSpec


def read_bytes(path, limit):
    data = bytearray()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["text"]):
        data.extend("".join(x for x in batch.column(0).to_pylist() if x).encode())
        if len(data) >= limit:
            break
    if len(data) < limit:
        raise ValueError(f"Need {limit} bytes in {path}")
    return torch.frombuffer(data[:limit], dtype=torch.uint8).long()


def digest(x):
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


def build(mode, seed):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=256, d_model=64, n_heads=1, n_layers=2,
                      d_ff=160, max_seq_len=256)
    spec = PluginSpec(mode, mode, "Attention", "Attention",
                      lambda cfg, layer_idx: ControlledAttention(cfg, mode))
    return NovelLabLM(cfg, spec)


@torch.no_grad()
def bpb(model, data, length=64):
    model.eval()
    xs, ys = data[:-1].view(-1, length), data[1:].view(-1, length)
    loss = sum(F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum").item()
               for x, y in zip(xs.split(16), ys.split(16)))
    return loss / xs.numel() / math.log(2)


def train(model, lr, train_data, starts, val):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.01)
    offsets = torch.arange(65)
    curve, elapsed = {}, 0.
    n = len(starts)
    for i, start in enumerate(starts, 1):
        model.train()
        begin = time.perf_counter()
        warm = max(n // 10, 1)
        mult = i / warm if i <= warm else .55 + .45 * math.cos(math.pi * (i-warm)/(n-warm))
        opt.param_groups[0]["lr"] = lr * mult
        batch = train_data[start[:, None] + offsets]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        elapsed += time.perf_counter() - begin
        if i in (n // 4, n // 2, n):
            curve[i] = bpb(model, val)
    return dict(val_bpb=curve[n], curve=curve, train_sec=elapsed,
                params=sum(p.numel() for p in model.parameters()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    p.add_argument("--lrs", nargs="+", type=float, default=[.002, .006])
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = p.parse_args()
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    train_data, val, test = [read_bytes(args.cache / f"wt103_{name}.parquet", size)
                             for name, size in (("train_0", 8000000), ("val", 16385), ("test", 65537))]
    starts = {seed: torch.randint(len(train_data)-64, (args.steps, 4),
                                  generator=torch.Generator().manual_seed(seed)) for seed in args.seeds}
    info = dict(torch=str(torch.__version__), cpu=platform.machine(), steps=args.steps,
                seeds=args.seeds, lrs=args.lrs, modes=args.modes, batch=4, length=64,
                data_sha256_int64=[digest(z) for z in (train_data, val, test)],
                start_sha256={s: digest(z) for s, z in starts.items()})
    (out / "protocol.json").write_text(json.dumps(info, indent=2) + "\n")
    rows = []
    for mode in args.modes:
        for lr in args.lrs:
            for seed in args.seeds:
                model = build(mode, seed)
                row = dict(mode=mode, lr=lr, seed=seed, **train(model, lr, train_data, starts[seed], val))
                print(mode, seed, lr, round(row['val_bpb'], 4), round(row['train_sec'], 2), flush=True)
                rows.append(row)
                torch.save(model.state_dict(), out / f"{mode}_{lr}_{seed}.pt")
                (out / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    # Pick one LR per method across seeds, before evaluating any test sequences.
    best = {m: min(args.lrs, key=lambda lr: statistics.mean(
        r["val_bpb"] for r in rows if r["mode"] == m and r["lr"] == lr)) for m in args.modes}
    (out / "selection.json").write_text(json.dumps(best, indent=2) + "\n")
    scores = []
    for mode, lr in best.items():
        for seed in args.seeds:
            model = build(mode, seed)
            model.load_state_dict(torch.load(out / f"{mode}_{lr}_{seed}.pt", weights_only=True))
            scores.append(dict(mode=mode, seed=seed, lr=lr, test_bpb=bpb(model, test),
                               long_bpb=bpb(model, test, 256)))
    (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
