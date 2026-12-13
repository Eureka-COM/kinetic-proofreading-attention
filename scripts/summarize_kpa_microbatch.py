"""Check fixed-token update timings and per-seed ratios."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_tuned import BASE, GATE, KPA, PARAMS, check

TAGS = ("combined", BASE, GATE, "packed")
SIZES = ("4", "8", "16", "32")


def summarize(d):
    check("RTX 5090" in d["gpu"] and d["length"] == 512, "different case")
    plan = [(s,k) for s,tags in ((3701,TAGS), (4073,TAGS[::-1])) for k in tags]
    check([(r["seed"],r["tag"]) for r in d["runs"]] == plan, "different order")
    hashes = {}
    for r in d["runs"]:
        name = KPA if r["tag"] in ("packed","combined") else r["tag"]
        h = r["shared_sha256"]
        check(r["idea"] == name and r["params"] == PARAMS[name] and r["tokens"] == 16384
              and r["lr"] == .001 and len(h) == 64 and hashes.setdefault(r["seed"],h) == h,
              "different initial state or model")
        check(len(r["pairs"]) == len(r["peaks"]) == 8 and set(r["checks"]) == set(SIZES), "missing data")
        for i,(p,q) in enumerate(zip(r["pairs"],r["peaks"])):
            j = i % 4
            order = SIZES[j:]+SIZES[:j]
            check(tuple(p) == tuple(q) == (order if i < 4 else order[::-1]) and
                  all(0 < x < math.inf for x in (*p.values(), *q.values())), "bad timing")
        check(all(math.isfinite(a["loss"]) and 0 <= a["grad_l2"] < math.inf
                  for a in r["checks"].values()), "invalid gradient check")
    check(len(set(hashes.values())) == 2, "duplicate seed")
    result = {}
    for tag in TAGS:
        group = [r for r in d["runs"] if r["tag"] == tag]
        rows = {}
        for n in SIZES:
            ms = median(p[n] for r in group for p in r["pairs"])
            ratios = [p["8"]/p[n] for r in group for p in r["pairs"]]
            rows[n] = dict(ms=ms, tok_s=16384000/ms, speedup=median(ratios),
                           speeds_by_seed=[median(p["8"]/p[n] for p in r["pairs"]) for r in group],
                           wins=sum(v>1 for v in ratios),
                           peak_gib=max(p[n] for r in group for p in r["peaks"])/2**30,
                           grad_l2=max(r["checks"][n]["grad_l2"] for r in group),
                           loss_max=max(abs(r["checks"][n]["loss"]) for r in group))
        result[tag] = rows
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path, nargs="?", default=Path("research/kpa_joint_precision/microbatch.json"))
    args = p.parse_args()
    print(json.dumps(summarize(json.loads(args.path.read_text())), indent=2, allow_nan=False))
