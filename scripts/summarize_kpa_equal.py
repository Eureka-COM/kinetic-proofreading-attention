"""Verify the equal-token runs against their paired wall-clock counterparts."""
import argparse
import json
from pathlib import Path

from scripts.summarize_kpa_tuned import (BASE, FINAL, GATE, HOLD_HASH, KPA, check, contrast, describe,
                                         grid, paired, score, select, valid_env, validate_final, wall)

MODELS = (KPA, GATE, BASE)


def equal(root, stem="equal"):
    return [json.loads((root/f"{stem}{s}.json").read_text()) for s in FINAL]


def summarize(pilots, finals, kernel, records, common=None):
    rates = select(pilots)["rates"]
    check(len(finals) == len(records) == len(FINAL), "missing final seed")
    groups, clocks = [], []
    check(kernel == dict(variant="reuse", tiles=[32, 32, 64, 16, 64, 16],
                         launch=[4, 1, 4, 1, 4, 1], direct=False), "expected short kernel")
    for i, (seed, d, timed) in enumerate(zip(FINAL, records, finals)):
        clock = validate_final(timed, seed, rates, kernel)
        env, rows = d["env"], d["runs"]
        check(valid_env(env) == valid_env(timed["env"]) and env["seed"] == seed
              and env["hold_sha256"] == HOLD_HASH and env["rates"] == rates and env["steps"] == 9766
              and env["kernel"] == "short", "wrong equal-token setup")
        shared, gate = paired(rows, seed, MODELS[i:]+MODELS[:i], rates)
        check(shared == clock[KPA]["shared_sha256"] and gate == clock[GATE]["gate_sha256"],
              "different weights between budgets")
        rng = {r["rng_end"] for r in rows}
        check(len(rng) == 1 and len(rng.pop()) == 64, "different sampling state")
        for r in rows:
            check(r["steps"] == 9766 and r["tokens"] == 160006144 and "test" not in r,
                  "wrong endpoint")
            score(r["hold"], 262144)
        groups.append({r["idea"]: r for r in rows})
        clocks.append(clock)
    check(len({g[KPA]["shared_sha256"] for g in groups}) == 3, "duplicate seed")
    result = {}
    for m in MODELS:
        rows = [g[m] for g in groups]
        result[m] = dict(lr=rates[m], hold=describe([r["hold"]["ppl"] for r in rows]),
                         val=describe([r["val"]["ppl"] for r in rows]),
                         seconds=describe([r["sec"] for r in rows]),
                         extra_tokens=describe([r["tokens"]-c[m]["tokens"] for r,c in zip(rows, clocks)]),
                         vs_timed=contrast([r["hold"]["loss"] for r in rows],
                                           [c[m]["hold"]["loss"] for c in clocks]))
    def delta(key, m):
        return contrast([g[KPA][key]["loss"] for g in groups], [g[m][key]["loss"] for g in groups])
    gaps = {m: delta("hold", m) for m in MODELS[1:]}
    for c in gaps.values():
        c["consistent"] = abs(c["mean"]) >= .02 and (c["wins"] == 3 or min(c["delta"]) > 0)
    if common is not None:
        return sensitivity(groups, records, common)
    return dict(seeds=list(FINAL), tokens=160006144, methods=result, hold_nll=gaps,
                val_nll={m: delta("val", m) for m in MODELS[1:]})


def sensitivity(groups, records, common):
    check(len(common) == len(FINAL), "missing fixed-rate record")
    methods = (KPA, GATE)
    rates = dict.fromkeys(methods, .001)
    fixed = []
    for i, (g, d, c) in enumerate(zip(groups, records, common)):
        check(c["env"] == dict(d["env"], rates=rates), "different fixed-rate environment")
        rows = c["runs"]
        shared, gate = paired(rows, FINAL[i], methods if i % 2 == 0 else methods[::-1], rates)
        check(shared == g[KPA]["shared_sha256"] and gate == g[GATE]["gate_sha256"],
              "different weights across rates")
        for r in rows:
            check(r["steps"] == 9766 and r["rng_end"] == g[KPA]["rng_end"] and "test" not in r,
                  "different sampling or endpoint")
            score(r["hold"], 262144)
        fixed.append({BASE: g[BASE], **{r["idea"]: r for r in rows}})
    def split(key):
        def change(m):
            return contrast([g[m][key]["loss"] for g in groups], [g[m][key]["loss"] for g in fixed])
        def diff(gs):
            return [g[KPA][key]["loss"]-g[GATE][key]["loss"] for g in gs]
        return dict(common_ppl={m: describe([g[m][key]["ppl"] for g in fixed]) for m in MODELS},
                    selected_minus_common={m: change(m) for m in methods},
                    kpa_minus_control={m: contrast([g[KPA][key]["loss"] for g in fixed],
                                                   [g[m][key]["loss"] for g in fixed]) for m in (GATE, BASE)},
                    gap_shift=contrast(diff(groups), diff(fixed)))
    return dict(seeds=list(FINAL), tokens=160006144, hold=split("hold"), val=split("val"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_tuned"))
    ap.add_argument("--common", action="store_true")
    args = ap.parse_args()
    root = args.root
    out = summarize(grid(root), wall(root), json.loads((root/"kernel.json").read_text()), equal(root),
                    equal(root, "common") if args.common else None)
    print(json.dumps(out, indent=2, allow_nan=False))
