"""Check fused RoPE and QKV storage in a full language-model step before any long trial."""
import argparse
from pathlib import Path

import torch
import triton
from torch.nn import functional as F

from scripts.kpa_budget import DEVICE, KPA, build, config, timed, update, write
from scripts.kpa_wall import configure
from tests.test_kpa_layout import layout_check


def variants():
    base = config("short")
    joint = dict(base, tiles=(*base["tiles"], 32, 16), launch=(*base["launch"], 2, 1))
    return dict(reference=base, packed=dict(base, direct=True, layout="fp32"),
                native=dict(base, direct=True, layout="native"),
                joint=dict(joint, direct=True, layout="fp32", joint=True),
                combined=dict(joint, direct=True, layout="native", joint=True))


def compare(model, opt, configs, x):
    def grads():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(x[:, :-1])
            loss = F.cross_entropy(z.flatten(0, 1), x[:, 1:].flatten())
        loss.backward()
        return loss.detach(), z.detach(), [p.grad.detach() for p in model.parameters()]

    configure(model, True, configs["reference"])
    loss, logits, ref = grads()
    norm = torch.stack([g.norm() for g in ref]).norm()
    result = {}
    for name, cfg in configs.items():
        configure(model, True, cfg)
        score, outputs, dst = grads()
        delta = [(a-b).norm() for a, b in zip(ref, dst)]
        max_abs = torch.stack([(a-b).abs().max() for a, b in zip(ref, dst)]).max()
        result[name] = dict(ref_loss=loss.item(), loss=score.item(),
                            logit_differences=int((logits != outputs).sum()),
                            grad_max_abs=max_abs.item(), grad_relative_l2=(torch.stack(delta).norm()/norm).item())
    return result


def bench(d, length, save):
    model, opt, _ = build(KPA, "125m", length, 380, "short", .001)
    x = torch.randint(50257, (4096//length, length+1), device=DEVICE)
    configs = d["configs"]
    row = dict(length=length, tokens=16384, pairs_ms=[], peaks=[])
    d["e2e"].append(row)
    row["initial"] = compare(model, opt, configs, x)
    print("initial", length, row["initial"], flush=True)
    save()

    def step():
        update(model, opt, lambda: (x[:, :-1], x[:, 1:]), 4)

    keys = list(configs)
    for i in range(-1, 10):
        order = keys[i%5:]+keys[:i%5]
        if i >= 5:
            order.reverse()
        pair, peak = {}, {}
        for key in order:
            configure(model, True, configs[key])
            torch.cuda.reset_peak_memory_stats()
            pair[key] = timed(step, 4)
            peak[key] = torch.cuda.max_memory_allocated()
        if i >= 0:
            row["pairs_ms"].append(pair)
            row["peaks"].append(peak)
            print(length, i, pair, flush=True)
            save()
    x.random_(0, 50257)
    row["updated"] = compare(model, opt, configs, x)
    save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
             configs=variants(), projection={}, e2e=[])
    def save():
        write(args.out, "packed", d)
    for width in (16, 64):
        for fp32 in (True, False):
            key = f"{width}_{fp32}"
            try:
                d["projection"][key] = layout_check(513, width, DEVICE, torch.bfloat16, fp32)
            except AssertionError as exc:
                d["projection"][key] = dict(failed=str(exc)[:450])
            print("projection", key, d["projection"][key], flush=True)
            save()
    for length in (512, 2048):
        bench(d, length, save)


if __name__ == "__main__":
    main()
