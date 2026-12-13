"""Post-hoc sensitivity of the 160M holdout crossover to the interpolation scale."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_budget import check
from scripts.summarize_kpa_long import (BASE, GATE, KPA, MATCH, SEEDS, describe, load, summarize)


def estimate(endpoints, target, log_scale):
    """Interpolate NLL in elapsed time, strictly within observed cooled endpoints."""
    check(all(a["sec"] < b["sec"] and a["hold"]["loss"] > b["hold"]["loss"]
              for a, b in zip(endpoints, endpoints[1:])), "non-monotone curve")
    for a, b in zip(endpoints, endpoints[1:]):
        lo, hi = a["hold"]["loss"], b["hold"]["loss"]
        if lo >= target >= hi:
            u = (lo-target)/(lo-hi)
            def lerp(key):
                x, y = a[key], b[key]
                return x*(y/x)**u if log_scale else x + u*(y-x)
            return dict(bracket=[a["tokens"], b["tokens"]], tokens=lerp("tokens"), sec=lerp("sec"))
    return None


def sensitivity(ds):
    summarize(ds)
    results = {}
    for method in (BASE, GATE, MATCH):
        pairs = []
        for seed, d in zip(SEEDS, ds):
            rows = {r["idea"]: r["endpoints"] for r in d["runs"]}
            target = rows[method][-1]
            row = dict(seed=seed, target_nll=target["hold"]["loss"], target_sec=target["sec"],
                       throughput_ratio=rows[KPA][-1]["tok_s"]/target["tok_s"])
            for scale in ("log", "linear"):
                p = estimate(rows[KPA], row["target_nll"], scale == "log")
                if p is not None:
                    p["break_even_speedup"] = p["sec"]/target["sec"]
                row[scale] = p
            pairs.append(row)
        results[method] = dict(pairs=pairs, speed_parity=describe([1/r["throughput_ratio"] for r in pairs]))
        for scale in ("log", "linear"):
            if all(r[scale] is not None for r in pairs):
                ratios = [r[scale]["break_even_speedup"] for r in pairs]
                results[method][scale] = dict(mean=mean(ratios), all_seeds=max(ratios),
                                               values=ratios)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_long"))
    print(json.dumps(sensitivity(load(ap.parse_args().root)), indent=2, allow_nan=False))
