"""Factorial comparison of dot precision and rate reductions in joint backward."""
import argparse
from pathlib import Path

import torch
import triton

from scripts.kpa_budget import DEVICE, KPA, build, timed, update, write
from scripts.kpa_packed import compare, configure, variants
from tests.test_joint_precision import errors


def candidates():
    base = variants()["combined"]
    return {name: dict(base, variant=variant, dot_prec=precision)
            for name, variant, precision in (("combined", "reuse", "tf32"), ("reduce", "reduce", "tf32"),
                                              ("bf16", "reuse", "bf16"), ("both", "reduce", "bf16"))}


def bench(length, configs):
    model, opt, _ = build(KPA, "125m", length, 1939, "short", .001)
    x = torch.randint(50257, (4096//length, length+1), device=DEVICE)
    all_cfg = dict(reference=variants()["reference"], **configs)
    row = dict(length=length, tokens=16384, initial=compare(model, opt, all_cfg, x), pairs=[])
    keys = list(configs)

    def step():
        update(model, opt, lambda: (x[:, :-1], x[:, 1:]), 4)

    for i in range(-1, 8):
        j = i % 4
        order = keys[j:]+keys[:j]
        if i >= 4:
            order.reverse()
        pair = {}
        x.random_(0, 50257)
        for key in order:
            configure(model, True, configs[key])
            pair[key] = timed(step, 3)
        if i >= 0:
            row["pairs"].append(pair)
        print(length, i, pair, flush=True)
    x.random_(0, 50257)
    row["updated"] = compare(model, opt, all_cfg, x)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
             configs=candidates(), checks={}, models=[])
    for name, cfg in d["configs"].items():
        d["checks"][name] = {f"{n}_{near}": errors(cfg["dot_prec"], cfg["variant"], n, DEVICE, near)
                             for n in (137, 513) for near in (False, True)}
        print("checked", name, flush=True)
        write(args.out, "precision", d)
    for n in (512, 2048):
        d["models"].append(bench(n, d["configs"]))
        write(args.out, "precision", d)


if __name__ == "__main__":
    main()
