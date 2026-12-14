"""Independent dense backends and compiled evaluation of all noisy queries."""
import argparse
import json
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention

from scripts.bench_kpa_screen import Bank, build
from scripts.kpa_screen import SPLITS, classify
from scripts.kpa_screen_followup import digits, predict
from scripts.kpa_screen_noise import ROOT, SEEDS, noisy


def backends(fn, q, bank, config):
    args = Bank(fn, q, bank)
    cfg = args.args(config)
    fn(*cfg)
    k = args.k.reshape(-1, 64)
    v = args.v
    scale = config[2]/8
    a = np.empty(len(k), dtype=np.float32)
    np_out = np.empty_like(args.y)
    queries = list(args.q.reshape(-1, 64))

    def native():
        fn(*cfg)

    def blas():
        for query, out in zip(queries, np_out):
            np.dot(k, query, out=a)
            a[:] -= a.max()
            a[:] *= scale
            np.exp(a, out=a)
            np.dot(a, v, out=out)
            out /= a.sum()

    tq = list(torch.from_numpy(args.q).reshape(-1, 1, 1, 1, 64))
    tk = torch.from_numpy(k)[None, None]
    tv = torch.from_numpy(v)[None, None]

    def sdpa():
        # Only materialize each return value, do not time a separate copy.
        for query in tq:
            scaled_dot_product_attention(query, tk, tv, scale=scale)

    torch_out = torch.cat([scaled_dot_product_attention(x, tk, tv, scale=scale)
                           for x in tq]).reshape(-1, 10).numpy()
    methods = dict(native=native, numpy=blas, torch=sdpa)
    wall = {m: [] for m in methods}
    rng = np.random.default_rng(514)
    for i in range(-2, 7):
        for method in rng.permutation(list(methods)):
            t = time.perf_counter_ns()
            methods[method]()
            elapsed = time.perf_counter_ns()-t
            if i >= 0:
                wall[method].append(elapsed/len(q)/1000)
    diffs = {m: float(np.abs(args.y-out).max()) for m, out in [("numpy", np_out), ("torch", torch_out)]}
    if max(diffs.values()) > 2e-5:
        raise ValueError(diffs)
    return dict(count=len(q), wall_us=wall, median={m: statistics.median(x) for m, x in wall.items()},
                max_abs=diffs)


def run(fn, path):
    inputs = json.loads((ROOT/"followup.json").read_text())
    chosen = inputs["synthetic"]["selected"]
    cfgs = {k: chosen[k] for k in ("dot", "screen_dot", "screen_kpa", "screen_power", "screen_min")}
    checks = {}
    for layout in ("quadrants", "haar"):
        x, bank, _ = digits(path, layout)
        for split in ("new", "official"):
            checks[layout+"_"+split] = backends(fn, x[SPLITS[split]][::4], bank, inputs[layout]["selected"]["dot"])
    rows = []
    for seed in SEEDS:
        q, bank, labels = noisy(seed)
        if seed == SEEDS[0]:
            checks["noise"] = backends(fn, q[256::4], bank, chosen["dot"])
        data = Bank(fn, q[256:], bank)
        row = {}
        outputs = {}
        for m, cfg in cfgs.items():
            fn(*data.args(cfg))
            outputs[m] = data.y.copy()
            row[m] = dict(correct=int((classify(data.y) == labels[256:]).sum()), changed=0, max_abs=0.)
        for i in range(0, len(data.q), 128):
            expected, _ = predict(q[256+i:256+i+128], bank, cfgs)
            for m, ref in expected.items():
                actual = outputs[m][i:i+128]
                row[m]["changed"] += int((classify(actual) != classify(ref)).sum())
                row[m]["max_abs"] = max(row[m]["max_abs"], float(np.abs(actual-ref).max()))
        rows.append(row)
    return dict(numpy=np.__version__, torch=torch.__version__, checks=checks, seeds=SEEDS, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        print(json.dumps(run(build(tmp), args.archive), indent=2, allow_nan=False))
