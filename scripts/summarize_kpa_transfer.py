"""Paired equal-token fidelity of faster implementations and optional timed arms."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_budget import check, contrast
from scripts.summarize_kpa_depth import describe
from scripts.summarize_kpa_packed import CONFIGS
from scripts.summarize_kpa_tuned import (FINAL, KPA, METHODS, PARAMS, PILOT, RATES, context_summary,
                                        grid, score, select, validate_final, validate_time, valid_env, wall)


def transfer(pilots, extra):
    select(pilots)
    env = extra["env"]
    check(valid_env(env) == valid_env(pilots[0]["env"]) and env["rates"] == list(RATES)
          and env["seeds"] == list(PILOT) and env["steps"] == 2500, "wrong fidelity protocol")
    base = {(r["seed"], r["lr"]): r for d in pilots for r in d["runs"] if r["idea"] == KPA}
    rows = extra["runs"]
    keys = {(s, lr, "combined") for s in PILOT for lr in RATES} | {(s, .001, "packed") for s in PILOT}
    check(len(rows) == 8 and {(r["seed"], r["lr"], r["tag"]) for r in rows} == keys, "incomplete grid")
    trials = []
    for r in rows:
        ref = base[r["seed"], r["lr"]]
        check(all(r[k] == ref[k] for k in ("idea", "params", "shared_sha256", "steps", "tokens"))
              and r["kernel"] == CONFIGS[r["tag"]] and 0 < r["sec"] < math.inf
              and not {"hold", "test", "context"}.intersection(r), "unpaired fidelity test")
        score(r["val"], 246784)
        trials.append(dict(seed=r["seed"], lr=r["lr"], tag=r["tag"],
                           nll_delta=r["val"]["loss"]-ref["val"]["loss"],
                           ppl=r["val"]["ppl"], ref_ppl=ref["val"]["ppl"]))
    gaps = [x["nll_delta"] for x in trials if x["tag"] == "combined"]
    ok = mean(gaps) <= .01 and max(gaps) <= .03
    return dict(trials=trials, mean_delta=mean(gaps), max_delta=max(gaps),
                exploratory_kernel=CONFIGS["combined"] if ok else None)


def supplements(pilots, finals, kernel, extra, exploratory):
    rates = select(pilots)["rates"]
    check(len(finals) == len(FINAL), "missing final record")
    groups = [validate_final(d, s, rates, kernel) for d, s in zip(finals, FINAL)]
    expected = {k: v for k, v in (("packed", extra), ("combined", exploratory)) if v is not None}
    for d, group, s in zip(finals, groups, FINAL):
        check(d["env"]["additional"] == expected and list(d["additional"]) == list(expected),
              "wrong supplementary arms")
        for tag, r in d["additional"].items():
            check(r["idea"] == KPA and r["seed"] == s and r["kernel"] == expected[tag]
                  and r["params"] == PARAMS[KPA] and r["shared_sha256"] == group[KPA]["shared_sha256"]
                  and r["lr"] == rates[KPA], "unpaired supplementary trial")
            score(r["val"], 246784)
            validate_time(r)
    result = {}
    for tag in expected:
        rows = [d["additional"][tag] for d in finals]
        loss = [r["hold"]["loss"] for r in rows]
        result[tag] = dict(hold=describe([r["hold"]["ppl"] for r in rows]),
                           val=describe([r["val"]["ppl"] for r in rows]),
                           tok_s=describe([r["tok_s"] for r in rows]), tokens=describe([r["tokens"] for r in rows]),
                           speedup=describe([r["tok_s"]/g[KPA]["tok_s"] for r,g in zip(rows, groups)]),
                           hold_nll={m: contrast(loss, [g[m]["hold"]["loss"] for g in groups]) for m in METHODS},
                           context=context_summary(rows))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path("research/kpa_tuned"))
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--kernel", action="store_true")
    args = ap.parse_args()
    def get(name):
        return json.loads((args.root/f"{name}.json").read_text())
    pilots = grid(args.root)
    result = transfer(pilots, get("transfer"))
    if args.final:
        result = supplements(pilots, wall(args.root), get("kernel"), get("extra_kernel"),
                             result["exploratory_kernel"])
    elif args.kernel:
        result = result["exploratory_kernel"]
    print(json.dumps(result, indent=2, allow_nan=False))
