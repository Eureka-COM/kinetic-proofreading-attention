"""CUDA Graph replay of four microbatches. Keep clipping and AdamW outside capture."""
import argparse
import gc
from pathlib import Path

import torch
import triton
from torch.nn import functional as F

from scripts.kpa_budget import BASE, DEVICE, GATE, KPA, build, timed, write
from scripts.kpa_packed import configure, variants

TAGS = ("reference", "gate", "packed", "base", "combined")


def backward(model, opt, source):
    opt.zero_grad(set_to_none=True)
    losses = []
    for batch in source.unbind():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        (loss / len(source)).backward()
        losses.append(loss.detach())
    return torch.stack(losses)


class Replay:
    """Caller keeps the same model, optimizer, shape, mode and device throughout."""

    def __init__(self, model, opt, sample):
        self.static = sample.clone()
        self.params = list(model.parameters())
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.loss = backward(model, opt, self.static)
        self.grads = [p.grad for p in self.params]
        if any(g is None for g in self.grads):
            raise RuntimeError("missing gradient")

    def __call__(self, source):
        self.static.copy_(source)
        for p, g in zip(self.params, self.grads):
            p.grad = g
        self.graph.replay()
        return self.loss


def bench(tag, length, seed):
    idea = {"base": BASE, "gate": GATE}.get(tag, KPA)
    model, opt, row = build(idea, "125m", length, seed, "short", .001)
    if idea == KPA:
        configure(model, True, variants()[tag])
    model.train()
    source = torch.randint(50257, (4, 4096//length, length+1), device=DEVICE)

    def eager(batch):
        return backward(model, opt, batch)

    def step(run):
        run(source)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()

    for _ in range(3):
        step(eager)
    torch.cuda.synchronize()
    replay = Replay(model, opt, source)

    def compare():
        source.random_(0, 50257)
        ref = eager(source)
        grads = [p.grad for p in model.parameters()]
        dst = replay(source)
        delta = [(a-b) for a, b in zip(grads, replay.grads)]
        def norm(values):
            return torch.stack([v.norm() for v in values]).norm()
        return dict(loss_max=(dst-ref).abs().max().item(), loss=dst.tolist(),
                    grad_max=torch.stack([d.abs().max() for d in delta]).max().item(),
                    relative_l2=(norm(delta)/norm(grads)).item())

    row.update(tag=tag, length=length, tokens=16384, before=compare(), pairs=[])
    step(replay)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(8):
        source.random_(0, 50257)
        pair = {}
        for key in (("graph", "eager") if i%2 else ("eager", "graph")):
            run = replay if key == "graph" else eager
            pair[key] = timed(lambda: step(run), 3)
        row["pairs"].append(pair)
    row["peak"] = torch.cuda.max_memory_allocated()
    row["after"] = compare()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
             triton=triton.__version__, runs=[])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for length in (512, 2048):
            for seed, tags in [(478, TAGS), (479, TAGS[::-1])]:
                for tag in tags:
                    print("start", tag, length, seed, flush=True)
                    row = bench(tag, length, seed)
                    d["runs"].append(row)
                    print("end", row["pairs"][-1], row["after"]["relative_l2"], flush=True)
                    write(args.out, "graph", d)
                    torch.cuda.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
