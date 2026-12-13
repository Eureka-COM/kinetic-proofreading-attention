"""Check replay vs eager using paired full-update measurements."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_tuned import BASE, GATE, KPA, PARAMS, check

TAGS = ("reference", "gate", "packed", "base", "combined")


def summarize(d):
    trials = [(length, seed, tag) for length in (512, 2048)
              for seed, tags in ((478, TAGS), (479, TAGS[::-1])) for tag in tags]
    rows = d["runs"]
    check("RTX 5090" in d["gpu"] and [(r["length"], r["seed"], r["tag"]) for r in rows] == trials,
          "unexpected experiment")
    hashes = {}
    for r in rows:
        idea = {"base": BASE, "gate": GATE}.get(r["tag"], KPA)
        h = r["shared_sha256"]
        check(r["idea"] == idea and r["params"] == PARAMS[idea] and r["lr"] == .001
              and len(h) == 64 and hashes.setdefault((r["length"],r["seed"]), h) == h,
              "wrong model")
        check(r["tokens"] == 16384 and r["peak"] > 0 and len(r["pairs"]) == 8, "wrong step protocol")
        for i, pair in enumerate(r["pairs"]):
            check(list(pair) == (["graph", "eager"] if i%2 else ["eager", "graph"])
                  and all(0 < t < math.inf for t in pair.values()), "missing paired timing")
        for stage in ("before", "after"):
            part = r[stage]
            check(len(part["loss"]) == 4 and all(0 < x < 100 for x in part["loss"])
                  and all(0 <= part[k] < math.inf for k in ("loss_max", "grad_max", "relative_l2")),
                  "invalid gradient metrics")
        check(r["before"]["loss"] != r["after"]["loss"], "unchanged replay output")
    result = {}
    for length in (512, 2048):
        methods = {}
        for tag in TAGS:
            group = [r for r in rows if r["tag"] == tag and r["length"] == length]
            pairs = [p for r in group for p in r["pairs"]]
            ratios = [p["eager"]/p["graph"] for p in pairs]
            methods[tag] = dict(eager_ms=median(p["eager"] for p in pairs),
                                graph_ms=median(p["graph"] for p in pairs),
                                speedup=median(ratios), wins=sum(x > 1 for x in ratios),
                                by_seed=[median(p["eager"]/p["graph"] for p in r["pairs"]) for r in group],
                                peak_mib=max(r["peak"] for r in group)/2**20,
                                errors={k: max(r[s][k] for r in group for s in ("before", "after"))
                                        for k in ("loss_max", "grad_max", "relative_l2")})
        result[str(length)] = methods
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, nargs="?", default=Path("research/kpa_long/graph.json"))
    args = ap.parse_args()
    print(json.dumps(summarize(json.loads(args.path.read_text())), indent=2, allow_nan=False))
