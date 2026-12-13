"""Recheck the 2x2 joint precision screen without CUDA."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_budget import check
from scripts.summarize_kpa_packed import CONFIGS, matches

TAGS = ("combined", "reduce", "bf16", "both")


def configs():
    return {k: dict(CONFIGS["combined"], variant="reduce" if k in ("reduce", "both") else "reuse",
                    dot_prec="bf16" if k in ("bf16", "both") else "tf32") for k in TAGS}


def summarize(d):
    check("RTX 5090" in d["gpu"] and d["configs"] == configs() and set(d["checks"]) == set(TAGS),
          "different device or settings")
    check([r["length"] for r in d["models"]] == [512, 2048], "missing lengths")
    result = {}
    for tag in TAGS:
        cases = d["checks"][tag]
        check(set(cases) == {f"{n}_{b}" for n in (137, 513) for b in (False, True)}, "missing parity case")
        for c in cases.values():
            check(set(c) == {"output", "dq", "dk", "dv", "g0", "g1"}
                  and all(0 <= e[k] < math.inf for e in c.values() for k in ("relative_l2", "max_abs")),
                  "invalid parity metrics")
        err = max(e["relative_l2"] for c in cases.values() for e in c.values())
        out = max(c["output"]["max_abs"] for c in cases.values())
        eligible = err <= .02 and out == 0
        trials = {}
        for r in d["models"]:
            check(len(r["pairs"]) == 8 and r["tokens"] == 16384, "incorrect budget")
            for i, p in enumerate(r["pairs"]):
                j = i%4
                order = TAGS[j:]+TAGS[:j]
                check(tuple(p) == (order if i < 4 else order[::-1]) and
                      all(0 < ms < math.inf for ms in p.values()), "wrong measurement order")
            ref = {s: r[s]["reference"] for s in ("initial", "updated")}
            check(matches(ref), "unstable short reference")
            metrics = [r[s][tag] for s in ("initial", "updated")]
            check(all(m["ref_loss"] == a["loss"] and 0 < m["loss"] < 100 and
                      0 <= m["grad_relative_l2"] < math.inf and 0 <= m["grad_max_abs"] < math.inf
                      for m, a in zip(metrics, ref.values())), "invalid model checks")
            grad = max(m["grad_relative_l2"] for m in metrics)
            loss = max(abs(m["ref_loss"]-m["loss"]) for m in metrics)
            ratios = [p["combined"]/p[tag] for p in r["pairs"]]
            trials[str(r["length"])] = dict(ms=median(p[tag] for p in r["pairs"]), speedup=median(ratios),
                                             wins=sum(x>1 for x in ratios), grad=grad, loss=loss)
            eligible &= grad <= .03 and loss <= .01
        row = trials["512"]
        result[tag] = dict(max_relative_l2=err, output_max=out, trials=trials,
                           pass_screen=eligible and row["speedup"] >= 1.015 and row["wins"] >= 6)
    passed = [k for k in TAGS if result[k]["pass_screen"]]
    winner = max(passed, key=lambda k: result[k]["trials"]["512"]["speedup"], default="combined")
    return dict(methods=result, winner=winner, kernel=configs()[winner])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, nargs="?", default=Path("research/kpa_joint_precision/precision.json"))
    args = ap.parse_args()
    print(json.dumps(summarize(json.loads(args.path.read_text())), indent=2, allow_nan=False))
