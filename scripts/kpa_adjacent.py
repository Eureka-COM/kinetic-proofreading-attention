"""Timing of the aligned two-block Flash-KPA training kernel vs dense reads."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
import triton

from lab.flash_kpa import flash_kpa_heads
from tests.test_adjacent import errors


def bench(t):
    b = max(1, 8192//t)
    shape = (b, 12, t, 64)
    xs = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    rates = [(torch.rand(1, 12, 3, 1, 1, device="cuda")+.1).requires_grad_() for _ in range(2)]
    dy = torch.randn_like(xs[0])
    delta = dy.float()

    def step(mode):
        if mode == "base":
            y = F.scaled_dot_product_attention(*xs, is_causal=True)
            torch.autograd.grad(y, xs, dy)
        else:
            y = flash_kpa_heads(*xs, *rates, read="plain" if mode == "full" else "adjacent",
                                span=512 if mode == "full" else int(mode), joint=True,
                                tiles=(32, 32, 32, 16), launch=(4, 1, 2, 1))
            torch.autograd.grad(y, xs+rates, delta)

    modes = ["base", "32", "64", "128"]
    if t <= 8192:
        modes.append("full")
    times = {m: [] for m in modes}
    for m in modes:
        for _ in range(3):
            step(m)
    torch.cuda.synchronize()
    n = 4 if t <= 2048 else 2
    for i in range(len(modes)*2):
        j = i % len(modes)
        for m in modes[j:]+modes[:j]:
            start = perf_counter()
            for _ in range(n):
                step(m)
            torch.cuda.synchronize()
            times[m].append((perf_counter()-start)*1000/n)
    med = {m: median(x) for m, x in times.items()}
    print(t, med, flush=True)
    return dict(t=t, b=b, h=12, ms=times, repeats=n, median=med)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    path = Path("out/adjacent.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    checks = {str(w): errors("cuda", 513, w, torch.bfloat16) for w in (32, 64, 128)}
    print(checks, flush=True)
    if not all(0 <= e < .02 for es in checks.values() for e in es):
        raise ValueError("gradient or forward mismatch")
    data = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                triton=triton.__version__, cuda=torch.version.cuda, checks=checks, rows=[])
    for t in (512, 2048, 8192, 32768):
        data["rows"].append(bench(t))
        path.write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
