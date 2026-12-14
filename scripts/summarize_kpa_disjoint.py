"""Validate matched training from scratch and summarize disjoint-prefix probes."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts import summarize_kpa_triad as main
from scripts.summarize_kpa_balanced import N, SPANS, validate_data
from scripts.summarize_kpa_context import check_quarters
from scripts.summarize_kpa_tuned import check, contrast, describe

SEEDS = main.SEEDS[:5]
MODES = ("gate", "hybrid", "kinetic", "gated", "mass")


def order(seed):
    i = SEEDS.index(seed)
    return [MODES[(i+j) % 5] for j in (0, 1, 4, 2, 3)]


def validate(record, reference, seed):
    ref = main.validate(reference, seed)
    env, rows = record["env"], record["runs"]
    validate_data(env)
    check(all(env[k] == reference["env"][k] for k in
              ("seed", "length", "fla", "torch", "cuda", "triton", "long_starts")), "different setup")
    check(len(env["probe"]) == 4 and all(0 <= e < .02 for e in env["probe"]), "direct kernel probe")
    check([r["mode"] for r in rows] == order(seed), "missing or reordered runs")
    steps = main.BRANCH+main.COOL
    for r in rows:
        m = r["mode"]
        alias = "kinetic" if m == "mass" else m
        check(all(r[k] == ref[alias][k] for k in
                  ("seed", "layers", "params", "lr", "bias_range", "shared_sha256", "gate_sha256"))
              and r["rng"] == ref[alias]["equal"]["rng"], "unpaired training")
        check(r["steps"] == steps and r["tokens"] == steps*16384 and r["sec"] > 0
              and math.isclose(r["sec"]*r["tok_s"], r["tokens"]), "budget mismatch")
        h = r["history"]
        check([x[0] for x in h] == list(range(128, steps+1, 128)) and
              all(0 < x[1] < 100 and 0 < x[2] <= r["sec"] for x in h) and
              all(x[2] < y[2] for x, y in zip(h, h[1:])), "history")
        check("test" not in r and ("replace" in r) == (m in ("kinetic", "mass")), "invalid intervention")
        for values in [r["holds"]] + ([r["replace"]] if "replace" in r else []):
            check(len(values) == SPANS, "incomplete spans")
            for v in values:
                check_quarters(v, N)
        check(r["donor_offset"] == SPANS//2 and len(r["distant"]) == SPANS and
              all(d["tokens"] == 512*N//main.LENGTH and 0 < d["original"] < 25
                  and 0 < d["swapped"] < 25 for d in r["distant"]), "invalid history probe")
    return {r["mode"]: r for r in rows}


def summarize(records, references):
    check(len(records) == len(SEEDS), "incomplete replication")
    groups = [validate(d, r, s) for d, r, s in zip(records, references, SEEDS)]
    methods = {}
    for m in MODES:
        rows = [g[m] for g in groups]
        item = main.budget(rows)
        methods[m] = item
        item["tok_s"] = describe([r["tok_s"] for r in rows])
        item["swapped_minus_original"] = contrast(*[
            [mean(v[k] for v in r["distant"]) for r in rows] for k in ("swapped", "original")])
        if "replace" in rows[0]:
            item["frozen_change"] = contrast([main.nll(r, "replace") for r in rows], item["nll"]["values"])
        if m != "mass":
            previous = [next(r for r in d["runs"] if r["mode"] == m) for d in references[:len(SEEDS)]]
            item["rerun_minus_main"] = contrast(item["nll"]["values"],
                                                 [main.nll(r["equal"]) for r in previous])
    pairs = {}
    for a, b in (("kinetic", "mass"), ("kinetic", "gated"), ("mass", "gated"),
                 ("kinetic", "gate"), ("kinetic", "hybrid"), ("hybrid", "gate")):
        item = contrast(methods[a]["nll"]["values"], methods[b]["nll"]["values"])
        item["speed"] = describe([g[a]["tok_s"]/g[b]["tok_s"] for g in groups])
        item["history_difference"] = contrast(methods[a]["swapped_minus_original"]["delta"],
                                              methods[b]["swapped_minus_original"]["delta"])
        pairs[a+"-"+b] = item
    return dict(seeds=list(SEEDS), tokens=(main.BRANCH+main.COOL)*16384,
                methods=methods, contrasts=pairs)


def load(root):
    return [json.loads((root/f"disjoint{s}.json").read_text()) for s in SEEDS]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_triad"))
    root = parser.parse_args().root
    print(json.dumps(summarize(load(root), main.load(root)), indent=2, allow_nan=False))
