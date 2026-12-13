"""Test independent dKV tiling and score layout with the original KPA formula."""
import argparse
import random
from unittest.mock import patch
from pathlib import Path
from statistics import median

import torch
import triton
from torch.nn import functional as F

from lab.flash_kpa import _flash_kpa_bwd_dkv_kernel, flash_kpa_triton
from scripts.kpa_budget import DEVICE, KPA, build, config, parity, timed, update, write


def candidates():
    cfg = config("short")
    for variant in ("reuse", "key_major", "reduce", "key_reduce"):
        for q, k in ((64, 16), (32, 16), (16, 16), (16, 32), (32, 32)):
            for warps in (4, 2, 8):
                yield dict(variant=variant, tiles=(*cfg["tiles"], q, k),
                           launch=(*cfg["launch"], warps, 1))


class RecordResources:
    """Capture the compiled kernel for the actual shape outside timed runs."""
    def __init__(self, row):
        self.row = row

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            kernel = _flash_kpa_bwd_dkv_kernel[grid](*args, **kwargs)
            self.row["resources"] = dict(regs=kernel.n_regs, spills=kernel.n_spills,
                                         shared=kernel.metadata.shared)
            return kernel
        return run


def check(cfg, prec, near=False):
    try:
        return parity(cfg["variant"], prec, DEVICE, 137, cfg["tiles"], launch=cfg["launch"], near=near)
    except AssertionError as exc:
        if near:
            return {"failed": str(exc)}
        raise


def screen(save):
    b, h, t = 8, 12, 512
    torch.manual_seed(380)
    packed = torch.randn(b, t, 3, h, 64, device=DEVICE)
    q, k, v = packed.transpose(1, 3).unbind(2)
    q, k = (x.unflatten(-1, (4, 16)).transpose(2, 3) for x in (q, k))
    inputs = [z.detach().requires_grad_() for z in (q[:, :, 0], k[:, :, 0], q[:, :, 1:],
              k[:, :, 1:], v, *(torch.randn(1, h, 3, 1, 1, device=DEVICE) for _ in range(2)))]
    grad = torch.randn_like(v)

    def step():
        y = flash_kpa_triton(*inputs[:5], F.softplus(inputs[5])+.001, F.softplus(inputs[6]), **cfg)
        torch.autograd.grad(y, inputs, grad)

    rows = []
    for cfg in candidates():
        row = dict(cfg=cfg, ms=[])
        rows.append(row)
        try:
            row["tf32"] = check(cfg, "tf32")
            with patch("lab.flash_kpa._flash_kpa_bwd_dkv_kernel", RecordResources(row)):
                step()
            timed(step, 5)
        except (AssertionError, triton.runtime.errors.OutOfResources) as exc:
            row["rejected"] = str(exc)[:250]
        print(cfg, row.get("rejected", "ok"), flush=True)
        save(rows)
    order = [r for r in rows if "rejected" not in r]
    rng = random.Random(957)
    for _ in range(9):
        rng.shuffle(order)
        for row in order:
            cfg = row["cfg"]
            row["ms"].append(timed(step, 30))
        save(rows)
    return rows


def compare(configs, length):
    model, opt, _ = build(KPA, "125m", length, 380, "short", .001)
    x = torch.randint(50257, (4096//length, length+1), device=DEVICE)
    def step():
        update(model, opt, lambda: (x[:, :-1], x[:, 1:]), 4)

    def measure(cfg, n):
        for block in model.blocks:
            a = block.attn
            a.flash_direct = cfg.get("direct", False)
            a.flash_variant = cfg["variant"]
            a.flash_tiles = cfg["tiles"]
            a.flash_launch = cfg["launch"]
        return timed(step, n)

    for cfg in configs.values():
        measure(cfg, 4)
    # Keep the optimizer running and balance order across pairs.
    pairs = []
    for i in range(8):
        order = list(configs)
        if i % 2:
            order.reverse()
        pairs.append({tag: measure(configs[tag], 4) for tag in order})
    return dict(length=length, tokens=16384, pairs_ms=pairs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("out"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__)
    rows = data["screen"] = screen(lambda r: write(args.out, "dkv", dict(data, screen=r)))
    write(args.out, "dkv", data)
    base = rows[0]["cfg"]
    valid = [r for r in rows[1:] if "rejected" not in r]
    best = min(valid, key=lambda r: median(r["ms"]))["cfg"]
    configs = data["configs"] = dict(reference=base, candidate=best)
    print(configs, flush=True)
    for tag, cfg in configs.items():
        data[tag] = dict(ieee=check(cfg, "ieee"), tf32=check(cfg, "tf32"),
                         near_ieee=check(cfg, "ieee", True), near_tf32=check(cfg, "tf32", True))
    write(args.out, "dkv", data)
    data["e2e"] = []
    for length in (512, 2048):
        data["e2e"].append(compare(configs, length))
        write(args.out, "dkv", data)
        print("complete", length, flush=True)


if __name__ == "__main__":
    main()
