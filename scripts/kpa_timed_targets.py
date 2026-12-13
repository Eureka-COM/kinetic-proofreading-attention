"""Post-hoc interpolation within the two measured cosine budgets for stock KPA."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_equal import BASE, FINAL, GATE, KPA, check, equal, grid, summarize, wall


def between(a, b, goal):
    t0, t1 = a["tokens"], b["tokens"]
    n0, n1 = a["hold"]["loss"], b["hold"]["loss"]
    check(0 < t0 < t1 and n0 > n1, "expected ordered budgets and losses")
    if not n1 <= goal <= n0:
        return None
    frac = (goal-n0)/(n1-n0)
    return dict(linear=t0+frac*(t1-t0), log=t0*(t1/t0)**frac)


def targets(root):
    clocks, fixed = wall(root), equal(root)
    summarize(grid(root), clocks, json.loads((root/"kernel.json").read_text()), fixed)
    result = {}
    for m in (BASE, GATE):
        runs = []
        for seed, d, f in zip(FINAL, clocks, fixed):
            g = {r["idea"]: r for r in d["runs"]}
            a = g[KPA]
            b = next(r for r in f["runs"] if r["idea"] == KPA)
            t = between(a, b, g[m]["hold"]["loss"])
            if t is None:
                runs.append(dict(seed=seed, tokens=None))
                continue
            runs.append(dict(seed=seed, tokens=t, tok_s={k: v/1500 for k,v in t.items()},
                             speedup={k: v/a["tokens"] for k,v in t.items()}))
        aggregate = None
        if all(x["tokens"] is not None for x in runs):
            aggregate = {name: {k: mean(r[name][k] for r in runs) for k in ("linear", "log")}
                         for name in ("tokens", "tok_s", "speedup")}
        result[m] = dict(runs=runs, mean=aggregate)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_tuned"))
    print(json.dumps(targets(ap.parse_args().root), indent=2, allow_nan=False))
