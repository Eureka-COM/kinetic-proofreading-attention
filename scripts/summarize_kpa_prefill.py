"""Verify tile-skip timings and output equality for the same window."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_budget import check


def summarize(d):
    modes = ["plain", "window", "local"]
    check(d["seed"] == 271 and d["width"] == 512 and "RTX 5090" in d["gpu"], "invalid setup")
    check([r["length"] for r in d["runs"]] == [512, 2048, 8192, 16384], "missing length")
    out = {}
    for r in d["runs"]:
        check(r["max_abs"] == [0., 0.], "local read changed the result")
        entry = {}
        for name in ("core", "prefill"):
            pairs = r[name]
            check(len(pairs) == 9, "missing trials")
            for i, p in enumerate(pairs):
                check(list(p) == modes[i%3:]+modes[:i%3] and all(0 < x < math.inf for x in p.values()),
                      "timing or order error")
            entry[name] = dict(ms={m: median(p[m] for p in pairs) for m in modes},
                               speedup=median(p["window"]/p["local"] for p in pairs),
                               wins=sum(p["window"]>p["local"] for p in pairs))
        out[str(r["length"])] = entry
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, nargs="?", default=Path("research/kpa_long/prefill.json"))
    print(json.dumps(summarize(json.loads(ap.parse_args().path.read_text())), indent=2, allow_nan=False))
