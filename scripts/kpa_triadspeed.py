"""Quantify the overlapping SDPA control's cost. No effect on the timed trials."""
import json
from pathlib import Path
from statistics import median

import fla
import torch
import torch.nn.functional as F
import triton

from lab.kpa_triad import Adjacent, install, local_sdpa
from lab.flash_adjacent import adjacent_softmax
from lab.flash_kpa import flash_kpa_heads
from scripts.kpa_budget import DEVICE, GATE, build, timed, update
from tests.test_flash_adjacent import check_softmax


def measure(names, run, n):
    for name in names:
        timed(lambda: run(name), 4)
    samples = {name: [] for name in names}
    for i in range(len(names)*2):
        j = i % len(names)
        order = names[j:]+names[:j]
        if i >= len(names):
            order = order[::-1]
        for name in order:
            samples[name].append(timed(lambda: run(name), n))
    return dict(samples=samples, median={k: median(v) for k, v in samples.items()}, repeats=n)


def core(t):
    shape = (16384//t, 12, t, 64)
    xs = [torch.randn(shape, device=DEVICE, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    rates = [(torch.rand(1, 12, 3, 1, 1, device=DEVICE)+.1).requires_grad_() for _ in range(2)]
    dy = torch.randn_like(xs[0])
    delta = dy.float()

    def step(name):
        if name == "kinetic":
            out = flash_kpa_heads(*xs, *rates, read="adjacent", span=64, joint=True,
                                  tiles=(32, 32, 32, 16), launch=(4, 1, 2, 1))
            torch.autograd.grad(out, xs+rates, delta)
        else:
            if name == "full":
                out = F.scaled_dot_product_attention(*xs, is_causal=True)
            else:
                out = (local_sdpa if name == "overlap" else adjacent_softmax)(*xs)
            torch.autograd.grad(out, xs, dy)

    return measure(["full", "overlap", "direct", "kinetic"], step, 12)


def model_bench():
    length = 8192
    models = {}
    for mode in ("gate", "gated", "local", "kinetic"):
        model, _, _info = build(GATE, "125m", length, 17329, "short", .0001)
        install(model, mode, length)
        models[mode] = model, torch.optim.AdamW(model.parameters(), lr=.0001, betas=(.9, .95))
    inputs = torch.randint(50257, (2, length+1), device=DEVICE)

    def step(name):
        mode = name.split("_")[0]
        model, opt = models[mode]
        for blk in model.blocks:
            if isinstance(blk.attn, Adjacent):
                blk.attn.direct_softmax = name.endswith("_direct")
        update(model, opt, lambda: (inputs[:, :-1], inputs[:, 1:]), 1)

    return measure(["gate", "gated", "local", "kinetic", "local_direct", "gated_direct"], step, 2)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    data = dict(torch=str(torch.__version__), triton=triton.__version__, fla=fla.__version__,
                gpu=torch.cuda.get_device_name(), tokens=16384, core={})
    data["check"] = check_softmax("cuda", 512, torch.bfloat16)
    if not all(0 <= e < .02 for e in data["check"]):
        raise ValueError(data["check"])
    path = Path("out/triadspeed.json")
    path.parent.mkdir(exist_ok=True)
    for t in (512, 2048, 8192):
        data["core"][t] = core(t)
        print(t, data["core"][t]["median"], flush=True)
        path.write_text(json.dumps(data, allow_nan=False))
    data["models"] = model_bench()
    print(data["models"]["median"], flush=True)
    path.write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
