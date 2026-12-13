"""Pair the missing RoPE controls to the original WSD endpoints."""
import argparse
import json
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_budget import check, contrast
from scripts.summarize_kpa_depth import describe
from scripts.summarize_kpa_long import (BASE, BUDGETS, GATE, KPA, MATCH, PARAMS, SEEDS, flatten,
                                        load, validate, validate_run)

PART, CAL, DOT, FULL = "GATE-PARTIAL", "CAL-PARTIAL", "BASE-PARTIAL", "KPA-FULL-ROPE"
METHODS = (PART, FULL, CAL, DOT)
PAIRS = {"kpa": (KPA, FULL), "gate": (PART, GATE), "calibrated": (CAL, MATCH), "sdpa": (DOT, BASE)}


def combine(original, extension, seed):
    ref = validate(original, seed)
    check(extension["env"] == original["env"], "different corpus, environment or training protocol")
    i = SEEDS.index(seed)
    rows = extension["runs"]
    check(tuple(r["idea"] for r in rows) == METHODS[i:]+METHODS[:i], "wrong RoPE controls")
    target = flatten(original["target"])
    check(all(abs(a-b) <= 2e-6 for a, b in zip(target, flatten(extension["target"]))),
          "different calibration target")
    for r in rows:
        m = r["idea"]
        common = {FULL: KPA, PART: GATE, CAL: MATCH, DOT: BASE}[m]
        validate_run(r, extension["env"], seed, PARAMS[common])
        check(r["shared_sha256"] == ref[common]["shared_sha256"], "weights differ")
        if m in (PART, CAL):
            check(r["gate_sha256"] == ref[common]["gate_sha256"], "gate weights differ")
            if m == PART:
                check(all(b == 0 for b in flatten(r["gate"]["bias"])), "nonzero gate bias")
            else:
                check(all(abs(x-y) < 4e-6 for x, y in zip(target, flatten(r["gate"]["gain"]))),
                      "incorrect gain")
        ref[m] = r
    return ref


def effects(loss):
    within = {}
    for j, width in enumerate(("16", "64")):
        kpa = loss[PAIRS["kpa"][j]]
        within[width] = {k: contrast(kpa, loss[p[j]]) for k, p in PAIRS.items() if k != "kpa"}
    interaction = {k: contrast(d["delta"], within["16"][k]["delta"]) for k, d in within["64"].items()}
    return dict(within=within, interaction=interaction,
                full_minus_partial={k: contrast(loss[b], loss[a]) for k, (a, b) in PAIRS.items()})


def summarize(original, extension):
    check(len(original) == len(extension) == 3, "missing seed")
    rows = [combine(a, b, seed) for a, b, seed in zip(original, extension, SEEDS)]
    check(len({r[KPA]["shared_sha256"] for r in rows}) == 3, "duplicate seed")
    endpoints = {}
    for j, step in enumerate(BUDGETS):
        p = {m: [r[m]["endpoints"][j] for r in rows] for pair in PAIRS.values() for m in pair}
        loss = {m: [v["hold"]["loss"] for v in xs] for m, xs in p.items()}
        tail = {m: [mean(v["context"]["2048"]["quarter_nll"][1:]) for v in xs] for m, xs in p.items()}
        endpoints[str(step)] = dict(tokens=step*16384,
            hold_ppl={m: describe([v["hold"]["ppl"] for v in xs]) for m, xs in p.items()},
            hold_nll=effects(loss), tail_nll=effects(tail))
    return dict(seeds=list(SEEDS), endpoints=endpoints)


def controls(root):
    return [json.loads((root/f"rope{s}.json").read_text()) for s in SEEDS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", type=Path, default=Path("research/kpa_long"))
    ap.add_argument("--rope", type=Path, default=Path("research/kpa_rope"))
    args = ap.parse_args()
    print(json.dumps(summarize(load(args.long), controls(args.rope)), indent=2, allow_nan=False))
