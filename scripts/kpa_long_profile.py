"""CUDA event timings for the 125M attention core, without a profiler daemon."""
from contextlib import ExitStack
from unittest.mock import patch

import torch
from torch.nn import functional as F

from lab import flash_kpa as flash


class TimedLaunch:
    def __init__(self, kernel, pairs, key):
        self.kernel, self.pairs, self.key = kernel, pairs, key

    def __getitem__(self, grid):
        call = self.kernel[grid]

        def launch(*args, **kwargs):
            begin, end = self.pairs[self.key]
            begin.record()
            result = call(*args, **kwargs)
            end.record()
            return result
        return launch


def profile(seed):
    from scripts.kpa_budget import config, timed, parity, DEVICE
    cfg = config("short")
    check = {p: parity("reuse", p, DEVICE, 137, cfg["tiles"], launch=cfg["launch"])
             for p in ("ieee", "tf32")}
    torch.manual_seed(seed)
    b, h, t = 8, 12, 512
    packed = torch.randn(b, t, 3, h, 64, device=DEVICE, dtype=torch.bfloat16)
    grad = torch.randn(b, t, h, 64, device=DEVICE).transpose(1, 2)
    a, c = (torch.randn(1, h, 3, 1, 1, device=DEVICE, requires_grad=True) for _ in range(2))

    def prepare():
        q, k, v = packed.transpose(1, 3).unbind(2)
        q, k = (x.unflatten(-1, (4, 16)).transpose(2, 3).float() for x in (q, k))
        return [x.detach().requires_grad_() for x in
                (q[:, :, 0], k[:, :, 0], q[:, :, 1:], k[:, :, 1:], v.float())]

    def run(inputs):
        y = flash.flash_kpa_triton(*inputs, F.softplus(a)+.001, F.softplus(c), **cfg)
        return torch.autograd.grad(y, (*inputs, a, c), grad)

    inputs = prepare()
    contiguous = [x.contiguous().detach().requires_grad_() for x in inputs]
    expected = run(inputs)
    for x, y in zip(expected, run(contiguous)):
        torch.testing.assert_close(x, y)
    samples = {k: [] for k in ("core", "cast_core", "contiguous")}
    cases = dict(core=lambda: run(inputs), cast_core=lambda: run(prepare()),
                 contiguous=lambda: run(contiguous))
    for step in cases.values():
        timed(step, 5)
    for i in range(6):
        for k in (list(cases) if i % 2 == 0 else list(reversed(cases))):
            samples[k].append(timed(cases[k], 25))

    # Instrumented times include launch gaps. Uninstrumented core above is the reference.
    names = dict(fwd="_flash_kpa_fwd_kernel", dq="_flash_kpa_bwd_dq_kernel",
                 dkv="_flash_kpa_bwd_dkv_kernel")
    records = []
    for _ in range(30):
        pairs = {k: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for k in (*names, "all", "cast", "pack")}
        for pair in pairs.values():
            for event in pair:
                event.record()
        records.append(pairs)
    torch.cuda.synchronize()
    current = {}
    with ExitStack() as stack:
        for key, name in names.items():
            stack.enter_context(patch.object(flash, name, TimedLaunch(getattr(flash, name), current, key)))
        for pairs in records:
            current.update(pairs)
            pairs["cast"][0].record()
            xs = prepare()
            pairs["cast"][1].record()
            pairs["all"][0].record()
            run(xs)
            pairs["all"][1].record()
            pairs["pack"][0].record()
            for x in xs[:2]:
                x.reshape(b*h, t, 16).contiguous()
            for x in xs[2:4]:
                x.permute(2, 0, 1, 3, 4).contiguous()
            xs[4].reshape(b*h, t, 64).contiguous()
            pairs["pack"][1].record()
    torch.cuda.synchronize()
    return dict(parity=check, timings_ms=samples, events_ms={
        k: [pairs[k][0].elapsed_time(pairs[k][1]) for pairs in records[5:]] for k in current})
