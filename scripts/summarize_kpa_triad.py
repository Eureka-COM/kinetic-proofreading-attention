"""Archive verification for the two-budget, six-arm KPA experiment."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_balanced import N, SPANS, validate_data
from scripts.summarize_kpa_context import check_quarters
from scripts.summarize_kpa_tuned import BASE, GATE, PARAMS, check, contrast, describe, score

SEEDS = (1301, 3511, 5557, 7523, 9601, 11551)
MODES = ("base", "gate", "hybrid", "local", "gated", "kinetic")
LENGTH, SECONDS, LR = 8192, 180, .001
WARM, BRANCH, COOL = 48, 560, 80


def order(seed):
    i = SEEDS.index(seed)
    return [MODES[(i+j) % 6] for j in (0, 1, 5, 2, 4, 3)]


PATTERNS = {
    "base": ["base"]*4, "gate": ["gate"]*4, "hybrid": ["linear"]*3+["gate"],
    **{m: [m, m, "linear", "gate"] for m in ("local", "gated", "kinetic")},
}
COUNTS = dict.fromkeys(MODES, PARAMS[GATE])
COUNTS["base"] = PARAMS[BASE]
COUNTS["local"] = PARAMS[BASE]+6*12*769
COUNTS["kinetic"] = COUNTS["local"]+6*12*6


def valid_hash(s):
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def validate(data, seed):
    env, rows = data["env"], data["runs"]
    validate_data(env)
    check(env["seed"] == seed and env["length"] == LENGTH and env["seconds"] == SECONDS
          and env["long_starts"] == env["train_n"]-(SPANS+1)*LENGTH
          and env["fla"] == "0.6.1", "invalid setup")
    p = env["probe"]
    check(p["state"] == [2, 3, 64, 64] and p["dtype"] == "torch.float32" and
          len(p["relative_l2"]) == 5 and len(env["local"]) == 4 and len(env["kinetic"]) == 6
          and all(0 <= x < .03 for x in [*p["relative_l2"], p["split_l2"], *env["local"], *env["kinetic"]]),
          "precision or shape mismatch")
    check([r["mode"] for r in rows] == order(seed), "missing or reordered runs")
    for field in ("shared_sha256", "gate_sha256", "branch_rng"):
        check(len({r[field] for r in rows}) == 1 and valid_hash(rows[0][field]), "unpaired "+field)
    check(len({r["equal"]["rng"] for r in rows}) == 1 and valid_hash(rows[0]["equal"]["rng"])
          and rows[0]["equal"]["rng"] != rows[0]["branch_rng"], "unpaired branch")
    for r in rows:
        mode, steps = r["mode"], r["steps"]
        check(r["layers"] == PATTERNS[mode]*3 and r["params"] == COUNTS[mode] and
              r["seed"] == seed and r["lr"] == LR and r["bias_range"] == [0., 0.], "different model")
        check(r["equal"]["steps"] == BRANCH+COOL <= steps and r["tokens"] == 16384*steps
              and SECONDS <= r["sec"] < SECONDS+2 and math.isclose(r["tokens"], r["sec"]*r["tok_s"])
              and 0 < r["branch_sec"] < SECONDS*.875 and valid_hash(r["rng"]), "budget mismatch")
        history = r["history"]
        check([u[0] for u in history] == list(range(200, steps, 200))+[steps]
              and all(0 < u[2] < 100 and 0 < u[1] <= r["sec"] for u in history)
              and history[-1][1] == r["sec"]
              and all(a[1] < b[1] for a, b in zip(history, history[1:])), "invalid training history")
        check(("mass" in r) == (mode == "kinetic") and "test" not in r, "unexpected intervention or test")
        check_quarters(r["val"], 245760)
        for values in (r["equal"]["holds"], r["holds"], r.get("mass", [])):
            if values:
                check(len(values) == SPANS, "missing hold")
                for v in values:
                    check_quarters(v, N)
        check(len(r["equal"]["holds"]) == len(r["holds"]) == len(r["reset"]) ==
              len(r["distant"]) == len(r.get("mass", r["holds"])) == SPANS, "missing spans")
        for reset, swap in zip(r["reset"], r["distant"]):
            score(reset, N)
            check(swap["tokens"] == 512*N//LENGTH and 0 < swap["original"] < 25
                  and 0 < swap["swapped"] < 25, "bad distant probe")
    return {r["mode"]: r for r in rows}


def nll(row, field="holds"):
    return mean(v["loss"] for v in row[field])


def budget(rows):
    losses = [nll(r) for r in rows]
    return dict(nll=describe(losses), ppl=describe([math.exp(v) for v in losses]))


def decision(deltas):
    if mean(deltas) <= -.01 and sum(x < 0 for x in deltas) >= 5:
        return "lead"
    if mean(deltas) >= .01 and sum(x > 0 for x in deltas) >= 5:
        return "deficit"
    return "unresolved"


def summarize(records):
    check(len(records) == len(SEEDS) and len({tuple(d["env"][k] for k in ("torch", "triton", "cuda"))
                                             for d in records}) == 1, "missing seeds or mixed software")
    groups = [validate(d, seed) for d, seed in zip(records, SEEDS)]
    for field in ("shared_sha256", "gate_sha256", "branch_rng"):
        check(len({g["gate"][field] for g in groups}) == len(groups), "duplicated seed")
    methods = {}
    for m in MODES:
        rows = [g[m] for g in groups]
        timed = budget(rows)
        methods[m] = dict(equal=budget([r["equal"] for r in rows]), timed=timed,
                          val_ppl=describe([r["val"]["ppl"] for r in rows]),
                          tokens=describe([r["tokens"] for r in rows]),
                          tok_s=describe([r["tok_s"] for r in rows]),
                          long_minus_reset=contrast(timed["nll"]["values"], [nll(r, "reset") for r in rows]))
    pairs = {}
    for left, right in (("hybrid", "gate"), ("kinetic", "gated"), ("kinetic", "local"),
                        ("kinetic", "hybrid"), ("gated", "local"), ("local", "hybrid"),
                        *((m, "gate") for m in ("local", "gated", "kinetic")),
                        *((m, "base") for m in MODES[1:])):
        entry = dict(speed=describe([g[left]["tok_s"]/g[right]["tok_s"] for g in groups]))
        for tag in ("timed", "equal"):
            entry[tag] = contrast(methods[left][tag]["nll"]["values"], methods[right][tag]["nll"]["values"])
        entry["val"] = contrast([g[left]["val"]["loss"] for g in groups],
                                [g[right]["val"]["loss"] for g in groups])
        entry["span_delta"] = [mean(g[left]["holds"][j]["loss"]-g[right]["holds"][j]["loss"]
                                    for g in groups) for j in range(SPANS)]
        entry["outcome"] = decision(entry["timed"]["delta"])
        pairs[f"{left}-{right}"] = entry
    mass = contrast([nll(g["kinetic"], "mass") for g in groups], methods["kinetic"]["timed"]["nll"]["values"])
    return dict(seeds=list(SEEDS), seconds=SECONDS, equal_tokens=(BRANCH+COOL)*16384,
                methods=methods, contrasts=pairs, mass_minus_kinetic=mass)


def load(root):
    return [json.loads((root/f"triad{s}.json").read_text()) for s in SEEDS]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_triad"))
    print(json.dumps(summarize(load(parser.parse_args().root)), indent=2, allow_nan=False))
