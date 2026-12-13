"""Replicate the dKV measurement on another device and test direct BF16 storage."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import triton

from lab.tasks_v3 import PublicTokenDataset
from scripts.kpa_budget import DEVICE, build, parity, timed, update, write
from scripts.kpa_tuned import BASE, FULL, GATE, KPA, full_rope
from scripts.kpa_wall import configure, reads
from tests.test_flash_heads import check_heads


def experiment(configs, length):
    model, opt, _ = build(KPA, "125m", length, 380, "short", .001)
    x = torch.randint(50257, (4096//length, length+1), device=DEVICE)

    def step():
        update(model, opt, lambda: (x[:, :-1], x[:, 1:]), 4)

    def measure(tag):
        configure(model, True, configs[tag])
        return timed(step, 4)

    tags = list(configs)
    for k in tags:
        measure(k)
    pairs, peak = [], {}
    for i in range(9):
        order = tags[i % 3:] + tags[:i % 3]
        row = {}
        for k in order:
            torch.cuda.reset_peak_memory_stats()
            row[k] = measure(k)
            peak.setdefault(k, []).append(torch.cuda.max_memory_allocated())
        pairs.append(row)
        print(length, i, row, flush=True)
    return dict(length=length, tokens=16384, pairs_ms=pairs, peak_bytes=peak)


def smoke(cfg):
    """Exercise every timed-trial evaluation on synthetic tokens before training."""
    tiny = object.__new__(PublicTokenDataset)
    tiny.tokens = np.random.default_rng(42).integers(0, 50257, 4097, dtype=np.uint16)
    tiny.n_tokens, tiny.seq_len = 4097, 512
    result = {}
    for m in (KPA, FULL, BASE, GATE):
        model, opt, _ = build(KPA if m == FULL else m, "125m", 2048, 380, "short", .001)
        if m == FULL:
            full_rope(model)
        configure(model, m in (KPA, FULL), cfg)
        result[m] = scores = reads(model, tiny, m in (KPA, FULL))
        prefix = scores["reset"]["quarter_nll"][0]
        if any(abs(s["quarter_nll"][0]-prefix) > .005 for s in scores.values()):
            raise ValueError("changed prefix")
        del model, opt
        print("reads", m, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dkv", type=Path, default=Path("research/kpa_long/dkv.json"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    configs = json.loads(args.dkv.read_text())["configs"]
    best = configs["candidate"]
    configs["direct"] = dict(best, direct=True)
    d = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
             triton=triton.__version__, configs=configs, parity={}, direct={}, e2e=[])
    for precision in ("ieee", "tf32"):
        d["parity"][precision] = parity(best["variant"], precision, DEVICE, 513, best["tiles"],
                                         launch=best["launch"])
        for dtype in (torch.float32, torch.bfloat16):
            key = f"{precision}_{dtype}"
            try:
                d["direct"][key] = check_heads(best, DEVICE, dtype, precision, 513)
            except AssertionError as exc:
                d["direct"][key] = dict(failed=str(exc)[:450])
            print(key, d["direct"][key], flush=True)
        write(args.out, "heads", d)
    for length in (512, 2048):
        d["e2e"].append(experiment(configs, length))
        write(args.out, "heads", d)
    d["reads"] = smoke(configs["direct"])
    write(args.out, "heads", d)


if __name__ == "__main__":
    main()
