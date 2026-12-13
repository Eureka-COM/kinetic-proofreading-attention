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


def sensitivity(a, b, extra, goal):
    # Check residuals of the stock curve at both measured faster kernels.
    # The alternative curve links different kernels and is only a diagnostic.
    result = {}
    for tag in ("packed", "combined"):
        x = extra[tag]
        check(a["tokens"] < x["tokens"] < b["tokens"], "outside calibration interval")
        residuals = {}
        for key, transform in (("linear", float), ("log", math.log)):
            left, mid, right = (transform(r["tokens"]) for r in (a, x, b))
            frac = (mid-left)/(right-left)
            estimate = a["hold"]["loss"]*(1-frac)+b["hold"]["loss"]*frac
            residuals[key] = x["hold"]["loss"]-estimate
        result[tag] = residuals
    mid = extra["combined"]
    bracket = (a, mid) if goal >= mid["hold"]["loss"] else (mid, b)
    t = between(*bracket, goal)
    return dict(residuals=result, via_combined=None if t is None else
                dict(tok_s={k: v/1500 for k,v in t.items()}, speedup={k: v/a["tokens"] for k,v in t.items()}))


def targets(root):
    clocks, fixed = wall(root), equal(root)
    summarize(grid(root), clocks, json.loads((root/"kernel.json").read_text()), fixed)
    from scripts.summarize_kpa_transfer import supplements, transfer
    def get(key):
        return json.loads((root/f"{key}.json").read_text())
    pilots = grid(root)
    supplements(pilots, clocks, get("kernel"), get("extra_kernel"),
                transfer(pilots, get("transfer"))["exploratory_kernel"])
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
            runs.append(dict(seed=seed, tokens=t,
                             diagnostics=sensitivity(a, b, d["additional"], g[m]["hold"]["loss"]),
                             tok_s={k: v/1500 for k,v in t.items()},
                             speedup={k: v/a["tokens"] for k,v in t.items()}))
        aggregate = None
        if all(x["tokens"] is not None for x in runs):
            aggregate = {name: {k: mean(r[name][k] for r in runs) for k in ("linear", "log")}
                         for name in ("tokens", "tok_s", "speedup")}
        via = None
        if aggregate and all(x["diagnostics"]["via_combined"] for x in runs):
            via = {name: {k: mean(r["diagnostics"]["via_combined"][name][k] for r in runs)
                          for k in ("linear", "log")} for name in ("tok_s", "speedup")}
        result[m] = dict(runs=runs, mean=aggregate, via_combined_mean=via)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_tuned"))
    print(json.dumps(targets(ap.parse_args().root), indent=2, allow_nan=False))
