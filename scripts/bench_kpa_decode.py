"""One-token latency with a populated KV cache. CPU time and elapsed are distinct."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from lab.kpa_decode import AttentionCache
from lab.model import ModelConfig, StandardCausalAttention
from lab.plugins.v3_iso_ablations import IsoKineticProofreadingAttention


@torch.no_grad()
def measure(length, repeats, inner):
    cfg = ModelConfig(d_model=768, n_heads=12, max_seq_len=length)
    kpa = IsoKineticProofreadingAttention(cfg).eval()
    sdpa = StandardCausalAttention(cfg).eval()
    sdpa.qkv.weight.copy_(torch.cat([p.weight for p in (kpa.q_proj, kpa.k_proj, kpa.v_proj)]))
    sdpa.proj.weight.copy_(kpa.out_proj.weight)
    x = torch.randn(1, length, cfg.d_model)
    caches = {"sdpa": AttentionCache(sdpa, 1, length), "kpa": AttentionCache(kpa, 1, length)}
    for cache in caches.values():
        cache.prefill(x[:, :-1])
    token = x[:, -1:]
    data = {k: {"cache_bytes": c.cache_bytes, "wall_ms": [], "cpu_ms": []}
            for k, c in caches.items()}
    for i in range(-4, repeats):
        order = list(caches) if i % 2 else list(reversed(caches))
        for name in order:
            cache = caches[name]
            t0, c0 = time.perf_counter_ns(), time.thread_time_ns()
            for _ in range(inner):
                # Reuse an identical prefix; the last slot is always overwritten.
                cache.length = length - 1
                y = cache.step(token)
            cpu = (time.thread_time_ns() - c0) * 1e-6 / inner
            wall = (time.perf_counter_ns() - t0) * 1e-6 / inner
            if not torch.isfinite(y).all():
                raise RuntimeError("nonfinite output")
            if i >= 0:
                data[name]["cpu_ms"].append(cpu)
                data[name]["wall_ms"].append(wall)
    for series in data.values():
        for key in ("wall_ms", "cpu_ms"):
            series["median_" + key] = statistics.median(series[key])
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    results = dict(torch=str(torch.__version__), arch=platform.machine(), threads=1,
                   dtype="float32", batch=1, heads=12, width=768, inner=5, repeats=21)
    results["by_length"] = {t: measure(t, results["repeats"], results["inner"])
                            for t in (64, 512, 2048, 4096)}
    with args.out.open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
