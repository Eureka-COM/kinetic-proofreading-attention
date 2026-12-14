"""Check candidate identity and time one-query-at-a-time KPA and controls."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

import numpy as np

from scripts.bench_kpa_screen import Bank, FLAGS, SOURCE
from scripts.kpa_screen import classify
from scripts.kpa_screen_followup import predict
from scripts.kpa_views import GROUPS, ROOT, dataset

VIEWS = Path(__file__).with_name("kpa_views_kernel.cpp")
TRIALS = 13


def build(tmp):
    target = Path(tmp)/"views.so"
    subprocess.run(["g++", *FLAGS, str(VIEWS), "-o", str(target)], check=True)
    lib = ct.CDLL(str(target))
    dense, sparse = lib.read_bank, lib.views
    dense.argtypes = [ct.c_int]*3 + [ct.c_void_p]*4 + [ct.c_float]*2 + [ct.c_void_p]*2
    sparse.argtypes = [ct.c_int]*3 + [ct.c_void_p]*5 + [ct.c_float]*2 + [ct.c_void_p]*3
    dense.restype = sparse.restype = None
    return dense, sparse


def pack8(keys):
    buf = np.zeros(((len(keys)+3)//4*4, 16), np.int8)
    buf[:len(keys)] = np.rint(keys[:, 0]*31.75).astype(np.int8)
    return buf.reshape(-1, 4, 4, 4).transpose(0, 2, 1, 3).copy()


class Inputs(Bank):
    def __init__(self, kernels, q, bank):
        super().__init__(kernels[0], q, bank)
        self.sparse = kernels[1]
        self.byte = pack8(self.k)
        if not all(np.allclose(np.linalg.norm(a, axis=-1), 4, atol=1e-5)
                   for a in (self.k, self.q)):
            raise ValueError("All view norms must be four")

    def call(self, cfg, use_bytes=False, trace=None):
        name, c, t = cfg
        if name in ("dot", "kpa"):
            return self.fn, self.args(cfg)
        rule = {"power": 0, "screen_power": 0, "screen_dot": 2, "screen_min": 4}[name]
        if use_bytes and name == "power":
            raise ValueError("Full-bank KPA does not use the prefilter")
        ptrs = [x.ctypes.data for x in (self.q, self.split, self.byte, self.v, self.y)]
        return self.sparse, (rule+int(use_bytes), len(self.q), len(self.k), *ptrs, c, t,
                             self.scratch.ctypes.data, self.ids.ctypes.data,
                             trace.ctypes.data if trace is not None else None)


def variants(selected):
    for name, cfg in selected.items():
        if name.startswith("matched") and cfg == selected[cfg[0]]:
            continue
        yield name, cfg, False
        if cfg[0].startswith("screen_"):
            yield name+"_int8", cfg, True


def verify(kernels, q, bank, labels, selected):
    stats = {name: dict(correct=0, changed=0, max_abs=0., kept=0, unequal_ids=0)
             for name, _, _ in variants(selected)}
    for s in range(0, len(q), 64):
        chunk = q[s:s+64]
        inputs = Inputs(kernels, chunk, bank)
        ref, _ = predict(chunk, bank, selected)
        trace = np.empty((len(chunk), len(bank[0])+1), dtype="i")
        baseline = {}
        for name, cfg, fast in variants(selected):
            target = name.removesuffix("_int8")
            fn, args = inputs.call(cfg, fast, trace)
            fn(*args)
            if not np.isfinite(inputs.y).all():
                raise ValueError("nonfinite attention")
            item = stats[name]
            expected = ref[target]
            item["correct"] += int((classify(inputs.y) == labels[s:s+64]).sum())
            item["changed"] += int((classify(inputs.y) != classify(expected)).sum())
            item["max_abs"] = max(item["max_abs"], float(np.max(np.abs(inputs.y-expected))))
            if cfg[0].startswith("screen_"):
                item["kept"] += int(trace[:, 0].sum())
                ids = [row[1:1+row[0]].copy() for row in trace]
                if not fast:
                    baseline[target] = ids
                else:
                    item["unequal_ids"] += sum(not np.array_equal(a, b)
                                              for a, b in zip(ids, baseline[target], strict=True))
            else:
                item["kept"] += len(chunk)*len(bank[0])
    return stats


def benchmark(kernels, q, bank, selected):
    subset = np.linspace(0, len(q)-1, 256, dtype=int)
    data = Inputs(kernels, q[subset], bank)
    calls = {name: data.call(cfg, fast) for name, cfg, fast in variants(selected)}
    rng = np.random.default_rng(61404)
    samples = {m: {"wall": [], "cpu": []} for m in calls}
    for i in range(-2, TRIALS):
        for m in rng.permutation(list(calls)):
            fn, args = calls[m]
            start, cpu = time.perf_counter_ns(), time.thread_time_ns()
            fn(*args)
            used = time.thread_time_ns()-cpu
            elapsed = time.perf_counter_ns()-start
            if i >= 0:
                samples[m]["wall"].append(elapsed/len(subset)/1000)
                samples[m]["cpu"].append(used/len(subset)/1000)
    for v in samples.values():
        v["median"] = statistics.median(v["wall"])
        v["iqr"] = np.quantile(v["wall"], [.25, .75]).tolist()
    return samples


def run(path, tmp):
    kernels = build(tmp)
    records = json.loads((ROOT/"results.json").read_text())
    out = {}
    for group in GROUPS:
        bank, _, (q, y) = dataset(path, group)
        cfg = records[group]["selected"]
        stats = verify(kernels, q, bank, y, cfg)
        timing = benchmark(kernels, q, bank, cfg)
        out[group] = dict(stats=stats, timing=timing, extra_bytes=pack8(bank[0]).nbytes)
    return dict(machine=platform.machine(), flags=FLAGS, compiler=subprocess.check_output(
        ["g++", "--version"], text=True).splitlines()[0],
        sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (SOURCE, VIEWS)}, results=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(args.path, tmp), indent=2, allow_nan=False))
