"""Benchmark skipping masked tiles during prefill. No KV cache or training."""
import argparse
from pathlib import Path

import torch
import triton

from lab.flash_kpa import flash_kpa_heads
from scripts.kpa_budget import DEVICE, KPA, build, config, timed, write

MODES = ("plain", "window", "local")


@torch.no_grad()
def prefill(model, ids):
    x = model.tok_emb(ids)
    for block in model.blocks:
        x = block(x)
    return model.lm_head(model.norm_f(x[:, -1]))


@torch.no_grad()
def benchmark(length):
    model, opt, _ = build(KPA, "125m", length, 271, "short", .001)
    model.eval()
    ids = torch.randint(50257, (1, length), device=DEVICE)
    cfg = config("short")
    q, k, v = (torch.randn(1, 12, length, 64, device=DEVICE) for _ in range(3))
    a, b = (torch.rand(1, 12, 3, 1, 1, device=DEVICE)+.001 for _ in range(2))
    for block in model.blocks:
        block.attn.flash_direct = True
        block.attn.flash_layout = "fp32"

    def core():
        return flash_kpa_heads(q, k, v, a, b, read=mode, **cfg)

    def full():
        return prefill(model, ids)

    def switch(name):
        for block in model.blocks:
            block.attn.flash_read = name

    data = dict(length=length, core=[], prefill=[])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for mode in MODES:
            switch(mode)
            timed(core, 4)
            timed(full, 2)
            if mode == "window":
                ref = (core(), full())
            if mode == "local":
                diffs = [(x-y).abs().max().item() for x, y in zip(ref, (core(), full()))]
                data["max_abs"] = diffs
                if any(diffs):
                    raise ValueError(("window mismatch", length, diffs))
        for i in range(9):
            order = MODES[i%3:]+MODES[:i%3]
            results, model_ms = {}, {}
            for mode in order:
                switch(mode)
                results[mode] = timed(core, 12 if length <= 2048 else 4)
                model_ms[mode] = timed(full, 4 if length <= 2048 else 2)
            data["core"].append(results)
            data["prefill"].append(model_ms)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                triton=triton.__version__, width=512, seed=271, runs=[])
    for length in (512, 2048, 8192, 16384):
        result = benchmark(length)
        data["runs"].append(result)
        write(args.out, "window", data)
        print(length, result["max_abs"], result["prefill"][-1], flush=True)


if __name__ == "__main__":
    main()
