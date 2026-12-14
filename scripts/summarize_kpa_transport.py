"""Paired pilot, deliberately separate from the long wall-clock trials."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from scripts.summarize_kpa_balanced import BASE, GATE, KPA, N, SPANS, SEEDS as PREV, validate_data
from scripts.summarize_kpa_joint_precision import summarize as select
from scripts.summarize_kpa_tuned import PARAMS, check, contrast, describe, score

SEEDS = (*PREV, 11213)
MODES = ("base", "gate", "transport", "fixed", "kpa")
STEPS, LR = 640, .001


def order(seed):
    i = SEEDS.index(seed)
    return [MODES[(i+j) % len(MODES)] for j in (0, 1, 4, 2, 3)]


def validate(record, seed, kernel):
    env = record["env"]
    validate_data(env)
    check(env["seed"] == seed and env["kernel"] == kernel and env["microbatch"] == 32, "bad setup")
    probe = env["probe"]
    check(len(probe["relative_l2"]) == 5 and all(0 <= e < .02 for e in probe["relative_l2"])
          and "FlashAttention" in probe["backend"], "failed CUDA sanity check")
    runs = record["runs"]
    check([r["mode"] for r in runs] == order(seed), "missing or reordered method")
    for col in ("shared_sha256", "rng", "gate_sha256"):
        hashes = {r[col] for r in runs if col != "gate_sha256" or r["mode"] not in ("base", "kpa")}
        check(len(hashes) == 1 and len(hashes.pop()) == 64, "unpaired "+col)
    for r in runs:
        idea = dict(base=BASE, kpa=KPA).get(r["mode"], GATE)
        check(r["idea"] == idea and r["params"] == PARAMS[idea] and r["seed"] == seed
              and r["lr"] == LR and (idea != GATE or r["bias_range"] == [0., 0.]), "wrong model")
        check(r["steps"] == STEPS and r["tokens"] == STEPS*16384 and 0 < r["sec"] < math.inf
              and math.isclose(r["tok_s"]*r["sec"], r["tokens"]), "wrong budget")
        h = r["history"]
        check([x[0] for x in h] == list(range(128, STEPS+1, 128))
              and all(0 < x[1] < 100 and 0 < x[2] <= r["sec"] for x in h)
              and all(a[2] < b[2] for a, b in zip(h, h[1:])), "bad learning curve")
        check(len(r["holds"]) == SPANS and "test" not in r, "bad evaluation")
        score(r["val"], 246784)
        for row in r["holds"]:
            score(row, N)
    return {r["mode"]: r for r in runs}


def summarize(records, kernel):
    check(len(records) == len(SEEDS) and len({tuple(d["env"][k] for k in ("torch", "triton", "cuda"))
                                             for d in records}) == 1, "incomplete or mixed fleet")
    groups = [validate(r, s, kernel) for r, s in zip(records, SEEDS)]
    for col in ("rng", "shared_sha256"):
        check(len({g["base"][col] for g in groups}) == len(groups), "repeated trial")
    methods = {}
    for mode in MODES:
        rows = [g[mode] for g in groups]
        nll = [mean(h["loss"] for h in r["holds"]) for r in rows]
        methods[mode] = dict(nll=describe(nll), hold_ppl=describe([math.exp(x) for x in nll]),
                             val_ppl=describe([r["val"]["ppl"] for r in rows]),
                             tok_s=describe([r["tok_s"] for r in rows]),
                             speed_vs_base=describe([g[mode]["tok_s"]/g["base"]["tok_s"] for g in groups]))
    pairs = {}
    for m in MODES:
        if m == "transport":
            continue
        a = "transport"
        pairs[m] = dict(hold=contrast(methods[a]["nll"]["values"], methods[m]["nll"]["values"]),
                        val=contrast([g[a]["val"]["loss"] for g in groups],
                                     [g[m]["val"]["loss"] for g in groups]),
                        speed_ratio=describe([g[a]["tok_s"]/g[m]["tok_s"] for g in groups]))
    fixed = pairs["fixed"]["hold"]
    criteria = dict(speed=pairs["base"]["speed_ratio"]["mean"] >= .95,
                    gate=pairs["gate"]["hold"]["mean"] <= .01,
                    burden=fixed["mean"] <= -.005 and fixed["wins"] >= 4)
    return dict(seeds=list(SEEDS), methods=methods, transport_minus=pairs, criteria=criteria,
                advance=all(criteria.values()))


def validate_fla(data):
    c = data["check"]
    check(data["fla"] == "0.6.1" and "RTX 5090" in data["gpu"], "unknown FLA setup")
    check(len(c["relative_l2"]) == 5 and c["state"] == [2, 3, 64, 64]
          and all(0 <= x < .03 for x in [*c["relative_l2"], c["split_l2"]]), "FLA mismatch")
    check([r["t"] for r in data["rows"]] == [512, 2048, 8192, 16384, 32768], "missing lengths")
    for row in data["rows"]:
        check(row["b"] == max(1, 8192//row["t"]) and row["h"] == 12
              and row["repeats"] == (6 if row["t"] < 16384 else 2), "bad FLA shape")
        check(set(row["ms"]) == {"base", "gate", "transport", "linear"}, "missing method")
        for mode, values in row["ms"].items():
            check(len(values) == 8 and all(0 < v < math.inf for v in values)
                  and median(values) == row["median"][mode], "bad timing")


def load(root):
    kernel = select(json.loads((root.parent/"kpa_joint_precision"/"precision.json").read_text()))["kernel"]
    records = [json.loads((root/f"transport{s}.json").read_text()) for s in SEEDS]
    validate_fla(json.loads((root/"fla.json").read_text()))
    return summarize(records, kernel)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_transport"))
    print(json.dumps(load(p.parse_args().root), indent=2, allow_nan=False))
