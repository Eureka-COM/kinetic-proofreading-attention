"""Equal effective batch across SDPA, head-gated SDPA and two KPA configurations."""
import argparse
import gc
from pathlib import Path

import torch
import triton
from torch.nn import functional as F

from scripts.kpa_budget import BASE, GATE, KPA, DEVICE, build, timed, update, write
from scripts.kpa_packed import variants, configure

TAGS = ("combined", BASE, GATE, "packed")
SIZES = (4, 8, 16, 32)


def gradients(model, opt, data, size):
    opt.zero_grad(set_to_none=True)
    losses = []
    for x in data.split(size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        (loss*(size/len(data))).backward()
        losses.append(loss.detach())
    return torch.stack(losses).mean(), [p.grad.detach() for p in model.parameters()]


def compare(model, opt, data):
    def norm(tensors):
        return torch.stack([t.norm() for t in tensors]).norm()
    loss, grads = gradients(model, opt, data, 8)
    ref = norm(grads)
    diff = {}
    for n in SIZES:
        x, g = gradients(model, opt, data, n)
        diff[str(n)] = dict(loss=(x-loss).item(), grad_l2=(norm([a-b for a,b in zip(g, grads)])/ref).item())
        del g
    return diff


def bench(tag, seed, data):
    idea = KPA if tag in ("packed", "combined") else tag
    model, opt, row = build(idea, "125m", 2048, seed, "short", .001)
    if idea == KPA:
        configure(model, True, variants()[tag])
    model.train()
    row.update(tag=tag, tokens=16384, checks=compare(model, opt, data), pairs=[], peaks=[])
    for i in range(-1, 8):
        j = i % len(SIZES)
        order = SIZES[j:]+SIZES[:j]
        if i >= len(SIZES):
            order = order[::-1]
        pair, peaks = {}, {}
        for n in order:
            chunks = [(x[:, :-1], x[:, 1:]) for x in data.split(n)]
            def step():
                batches = iter(chunks)
                update(model, opt, lambda: next(batches), len(chunks))
            torch.cuda.reset_peak_memory_stats()
            pair[str(n)] = timed(step, 3)
            peaks[str(n)] = torch.cuda.max_memory_allocated()
        if i >= 0:
            row["pairs"].append(pair)
            row["peaks"].append(peaks)
        print(seed, tag, i, pair, flush=True)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("out"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
             length=512, runs=[])
    for seed, names in ((3701, TAGS), (4073, TAGS[::-1])):
        torch.manual_seed(seed)
        data = torch.randint(50257, (32, 513), device=DEVICE)
        for tag in names:
            print("start", seed, tag, flush=True)
            d["runs"].append(bench(tag, seed, data))
            write(args.out, "microbatch", d)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
