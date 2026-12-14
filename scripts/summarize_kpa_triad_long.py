"""Verify the 40.96M extension without importing CUDA or the training implementation."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts import summarize_kpa_triad as main
from scripts.summarize_kpa_balanced import N, SPANS, validate_data
from scripts.summarize_kpa_context import check_quarters
from scripts.summarize_kpa_tuned import check, contrast, describe

SEEDS = (1987, 4271, 8179)
MODES = ("kinetic", "gated", "calibrated")


def flat(matrix):
    check(len(matrix) == 6 and all(len(a) == 12 for a in matrix), "missing local heads")
    return [x for layer in matrix for x in layer]


def validate(record, seed):
    env, rows = record["env"], record["runs"]
    validate_data(env)
    check(env["seed"] == seed and env["length"] == main.LENGTH and env["fla"] == "0.6.1"
          and env["long_starts"] == env["train_n"]-(SPANS+1)*main.LENGTH, "different setup")
    check(len(env["probe"]) == 4 and all(0 <= e < .02 for e in env["probe"]), "long kernel parity")
    i = SEEDS.index(seed)
    check(tuple(r["mode"] for r in rows) == MODES[i:]+MODES[:i], "incomplete or reordered runs")
    for k in ("rng", "branch_rng", "shared_sha256", "gate_sha256"):
        check(len({r[k] for r in rows}) == 1 and main.valid_hash(rows[0][k]), "unpaired "+k)
    check(len({r["equal"]["rng"] for r in rows}) == 1 and main.valid_hash(rows[0]["equal"]["rng"]),
          "unpaired branch")
    for r in rows:
        m = r["mode"]
        name = "gated" if m == "calibrated" else m
        check(r["layers"] == main.PATTERNS[name]*3 and r["params"] == main.COUNTS[name]
              and r["seed"] == seed and r["lr"] == main.LR and r["bias_range"] == [0., 0.],
              "different model")
        check(r["steps"] == 2500 and r["tokens"] == 40960000 and r["equal"]["steps"] == 640
              and r["sec"] > 0 and math.isclose(r["sec"]*r["tok_s"], r["tokens"]), "budget")
        h = r["history"]
        check([x[0] for x in h] == list(range(250, 2501, 250)) and
              all(0 < x[1] < 100 and 0 < x[2] <= r["sec"] for x in h) and
              all(x[2] < y[2] for x, y in zip(h, h[1:])), "history")
        check(all(0 < x < 1 for x in flat(r["gain"])), "invalid gains")
        if name == "gated":
            check(all(x == 0 if m == "gated" else -16 < x < 16 for x in flat(r["local_bias"])),
                  "invalid gate biases")
        for row in [r, r["equal"]]:
            check("test" not in row and len(row["holds"]) == SPANS, "unexpected split")
            for v in row["holds"]:
                check_quarters(v, N)
    by = {r["mode"]: r for r in rows}
    check(gap(by) <= .003, "unmatched calibration")
    return by


def gap(by):
    a, b = (flat(by[m]["gain"]) for m in ("kinetic", "calibrated"))
    return max(abs(x-y) for x, y in zip(a, b))


def summarize(records):
    check(len(records) == len(SEEDS) and len({tuple(d["env"][k] for k in ("torch", "triton", "cuda"))
                                             for d in records}) == 1, "software or missing seeds")
    groups = [validate(d, seed) for d, seed in zip(records, SEEDS)]
    for field in ["shared_sha256", "gate_sha256", "rng"]:
        check(len({g["kinetic"][field] for g in groups}) == len(groups), "repeated seed")
    methods = {}
    for m in MODES:
        rows = [g[m] for g in groups]
        methods[m] = dict(short=main.budget([r["equal"] for r in rows]), long=main.budget(rows),
                          gain=describe([mean(flat(r["gain"])) for r in rows]),
                          tok_s=describe([r["tok_s"] for r in rows]))
    pairs = {}
    for a, b in (("kinetic", "gated"), ("kinetic", "calibrated"), ("calibrated", "gated")):
        item = {k: contrast(methods[a][k]["nll"]["values"], methods[b][k]["nll"]["values"])
                for k in ("short", "long")}
        item["speed"] = describe([g[a]["tok_s"]/g[b]["tok_s"] for g in groups])
        pairs[a+"-"+b] = item
    lead = all(pairs["kinetic-"+m]["long"]["mean"] <= -.01 and
               pairs["kinetic-"+m]["long"]["wins"] == 3 for m in MODES[1:])
    return dict(seeds=list(SEEDS), tokens=40960000, max_gain_error=max(map(gap, groups)),
                methods=methods, contrasts=pairs, promising=lead)


def load(root):
    return [json.loads((root/f"extended{s}.json").read_text()) for s in SEEDS]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_triad"))
    print(json.dumps(summarize(load(parser.parse_args().root)), indent=2, allow_nan=False))
