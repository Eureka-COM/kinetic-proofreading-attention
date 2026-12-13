"""Atomic dQ trial, paired with the original two-pass kernel. Synthetic data only."""
import argparse
import random
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import triton

import lab.flash_kpa as flash
from lab.flash_kpa_joint import flash_kpa_joint
from scripts.kpa_budget import DEVICE, KPA, build, config, timed, update, write
from tests.test_flash_heads import check_heads
from tests.test_flash_joint import compare

BASE = config("short")
ORIGINAL = flash.flash_kpa_triton
HEADS = flash.flash_kpa_heads


def inputs(length):
    torch.manual_seed(347)
    b, h = max(1, 4096//length), 12
    q, k = (torch.randn(b, h, 4, length, 16, device=DEVICE) for _ in range(2))
    v = torch.randn(b, h, length, 64, device=DEVICE)
    g, r = (torch.rand(1, h, 3, 1, 1, device=DEVICE)+.1 for _ in range(2))
    return [x.detach().requires_grad_() for x in (q[:, :, 0], k[:, :, 0], q[:, :, 1:], k[:, :, 1:], v, g, r)]


def run_core(length, variants, n):
    xs = inputs(length)
    grad = torch.randn_like(xs[4])
    def step():
        y = (ORIGINAL(*xs, **BASE) if cfg is None else flash_kpa_joint(*xs, **cfg))
        return torch.autograd.grad(y, xs, grad)

    rows = []
    for cfg in variants:
        row = dict(cfg=cfg, ms=[])
        rows.append(row)
        try:
            if cfg:
                row["tf32"] = compare(DEVICE, 137, precision="tf32", **cfg)
            timed(step, 3)
        except (AssertionError, triton.runtime.errors.OutOfResources) as e:
            row["rejected"] = str(e)[:220]
        print("core", length, cfg, row.get("rejected", "ok"), flush=True)
    rng = random.Random(284)
    order = [r for r in rows if "rejected" not in r]
    for _ in range(7):
        rng.shuffle(order)
        for row in order:
            cfg = row["cfg"]
            row["ms"].append(timed(step, n))
    return dict(length=length, rows=rows)


def check_dq(best, length):
    xs = inputs(length)
    grad = torch.randn_like(xs[4])
    def run(joint):
        y = flash_kpa_joint(*xs, **best) if joint else ORIGINAL(*xs, **BASE)
        return torch.cat([g.flatten() for g in torch.autograd.grad(y, [xs[0], xs[2]], grad)])
    ref, new = run(False), run(True)
    dif = (ref-new).abs()
    return dict(max_abs=dif.max().item(),
                relative_l2=(dif.norm()/ref.norm()).item(),
                repeat_max=[(run(True)-new).abs().max().item() for _ in range(4)])


def updates(best, length):
    def dispatch(*args, **kw):
        if mode == "joint":
            return flash_kpa_joint(*args, **best)
        return ORIGINAL(*args, **kw)

    def heads(q, k, v, *args, **kw):
        if mode == "fp32":
            q, k, v = q.float(), k.float(), v.float()
        return HEADS(q, k, v, *args, **kw)

    model, opt, _ = build(KPA, "125m", length, 380, "short", .001)
    x = torch.randint(50257, (4096//length, length+1), device=DEVICE)
    def step():
        update(model, opt, lambda: (x[:, :-1], x[:, 1:]), 4)

    modes = ["reference", "joint", "fp32", "native"]
    results = []
    with patch.object(flash, "flash_kpa_triton", dispatch), patch.object(flash, "flash_kpa_heads", heads):
        for i in range(-1, 8):
            row = {}
            for mode in modes[i%4:]+modes[:i%4]:
                for b in model.blocks:
                    b.attn.flash_direct = mode in ("fp32", "native")
                row[mode] = timed(step, 4)
            if i >= 0:
                results.append(row)
                print(length, i, row, flush=True)
    return dict(length=length, pairs_ms=results, tokens=16384)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
             triton=triton.__version__, core=[], dq={}, direct={}, e2e=[])
    def save():
        write(args.out, "joint", d)
    variants = [dict(tiles=(32, 32, q, k), launch=(4, 1, w, 1))
                for (q, k) in ((32, 16), (16, 16), (16, 32), (32, 32), (64, 16)) for w in (2, 4)]
    screen = run_core(512, [None]+variants, 20)
    d["core"].append(screen)
    best = d["candidate"] = min((r for r in screen["rows"][1:] if "rejected" not in r),
                                 key=lambda r: median(r["ms"]))["cfg"]
    save()
    print("best", best, flush=True)
    d["parity"] = {prec: compare(DEVICE, 513, precision=prec, **best) for prec in ("ieee", "tf32")}
    for length, n in ((512, 12), (2048, 6), (8192, 2)):
        d["core"].append(run_core(length, [None, best], n))
        d["dq"][str(length)] = check_dq(best, length)
        save()
    for length in (137, 512, 513, 2048):
        for dtype in (torch.bfloat16, torch.float32):
            key = f"{length}_{dtype}"
            d["direct"][key] = check_heads(BASE, DEVICE, dtype, "tf32", length, details=True)
        save()
    for length in (512, 2048):
        d["e2e"].append(updates(best, length))
        save()


if __name__ == "__main__":
    main()
