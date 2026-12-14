"""Compile, check and time the CPU attention kernels with one resident bank."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import statistics as stats
import subprocess
import tempfile
import time

import numpy as np

from scripts.kpa_screen import SPLITS, classify
from scripts.kpa_screen_followup import FAMILIES, digits, predict, synthetic
from scripts.kpa_screen_noise import ROOT, noisy

SOURCE = Path(__file__).with_name("kpa_screen_kernel.cpp")
FLAGS = ["-std=c++17", "-Ofast", "-mcpu=native", "-fPIC", "-shared"]
REPEATS = 11


def build(directory):
    lib = Path(directory)/"read.so"
    subprocess.run(["g++", *FLAGS, str(SOURCE), "-o", str(lib)], check=True)
    fn = ct.CDLL(str(lib)).read_bank
    fn.restype = None
    fn.argtypes = [ct.c_int]*3 + [ct.c_void_p]*4 + [ct.c_float]*2 + [ct.c_void_p]*2
    return fn


def packed(k):
    return np.concatenate((k[:, :1].ravel(), k[:, 1:].ravel())).astype("f")


class Bank:
    def __init__(self, fn, q, bank):
        self.fn = fn
        self.q = np.ascontiguousarray(q, dtype="f")
        self.k, self.v = [np.ascontiguousarray(x, dtype="f") for x in bank]
        self.split = packed(self.k)
        self.y = np.empty((len(q), 10), "f")
        self.scratch = np.empty(len(self.k), "f")
        self.ids = np.empty(len(self.k), "i")
        if (self.q.shape[1:] != (4, 16) or self.k.shape[1:] != (4, 16)
                or self.v.shape != (len(self.k), 10) or not len(self.k)):
            raise ValueError("expected q and k of width 4x16 and v of width 10")

    def args(self, cfg):
        method, threshold, temp = cfg
        k = self.split if method.startswith("screen_") else self.k
        return (FAMILIES.index(method), len(self.q), len(self.k),
                self.q.ctypes.data, k.ctypes.data, self.v.ctypes.data, self.y.ctypes.data,
                threshold, temp, self.scratch.ctypes.data, self.ids.ctypes.data)


def timed(fn, q, bank, labels, selected):
    # Exclude aliases with identical parameters from the timing rotation.
    methods = {}
    aliases = {}
    for name, cfg in selected.items():
        original = next((m for m in methods if cfg == methods[m]), None)
        if original is None:
            methods[name] = cfg
        else:
            aliases[name] = original
    data = Bank(fn, q, bank)
    arguments = {m: data.args(cfg) for m, cfg in methods.items()}
    actual = {}
    for m, args in arguments.items():
        fn(*args)
        actual[m] = data.y.copy()
    rows = {m: dict(wall_us=[], cpu_us=[], fp32_correct=int((classify(a) == labels).sum()),
                    max_abs=0., changed=0) for m, a in actual.items()}
    for i in range(0, len(q), 128):
        expected, _ = predict(q[i:i+128], bank, methods)
        for m, ref in expected.items():
            y = actual[m][i:i+128]
            rows[m]["max_abs"] = max(rows[m]["max_abs"], float(np.abs(ref-y).max()))
            rows[m]["changed"] += int((classify(y) != classify(ref)).sum())
            if not np.isfinite(y).all():
                raise ValueError(m)
    rng = np.random.default_rng(413)
    order = []
    for rep in range(-2, REPEATS):
        names = rng.permutation(list(methods)).tolist()
        if rep >= 0:
            order.append(names)
        for m in names:
            args = arguments[m]
            start = time.perf_counter_ns()
            cpu = time.thread_time_ns()
            fn(*args)
            elapsed_cpu = time.thread_time_ns()-cpu
            elapsed = time.perf_counter_ns()-start
            if rep >= 0:
                rows[m]["wall_us"].append(elapsed/len(q)/1e3)
                rows[m]["cpu_us"].append(elapsed_cpu/len(q)/1e3)
    for m, row in rows.items():
        row["median"] = stats.median(row["wall_us"])
        row["cpu_median"] = stats.median(row["cpu_us"])
        row["iqr"] = np.quantile(row["wall_us"], [.25,.75]).tolist()
    return dict(count=len(q), methods=rows, aliases=aliases, order=order)


def bench(path, directory):
    data = json.loads((ROOT/"followup.json").read_text())
    fn = build(directory)
    result = {}
    for layout in ("quadrants", "haar"):
        x, bank, y = digits(path, layout)
        for split in ("new", "official"):
            s = SPLITS[split]
            result[layout+"_"+split] = timed(fn, x[s], bank, y[s], data[layout]["selected"])
    for key in ("contrast", "ordinary", "noise"):
        q, bank, labels = noisy(53001) if key == "noise" else synthetic(52001, key == "ordinary")
        result[key] = timed(fn, q[256:], bank, labels[256:], data["synthetic"]["selected"])
    return dict(arch=platform.machine(), compiler=subprocess.check_output(
                ["g++", "--version"], text=True).splitlines()[0], flags=FLAGS, threads=1,
                source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), results=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(bench(args.archive, directory), indent=2, allow_nan=False))
