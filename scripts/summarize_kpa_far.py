"""Check the complete distant-read study and summarize matched effects on CPU."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from scripts.summarize_kpa_budget import check, contrast
from scripts.summarize_kpa_depth import describe, score

SEEDS = (223, 1091, 4093)
FAR, NEAR, MASS, GLOBAL, DOT = METHODS = (
    "KPA-FAR", "KPA-NEAR", "KPA-FAR-MASS", "KPA-GLOBAL", "KPA-FAR-DOT")
PARAMS = dict(zip(METHODS, (33479544, 33479472, 33479544, 33479472, 33479484)))
COUNTS = ("correct", "swap_correct", "both", "changed", "missing")


def validate_row(r):
    idea = r["idea"]
    check(r["params"] == PARAMS[idea] and r["lr"] == .0018 and r["steps"] == 1280
          and r["tokens"] == 10485760 and 0 < r["sec"] < math.inf
          and math.isclose(r["tok_s"]*r["sec"], r["tokens"]), "LM budget")
    score(r["val"], 247040)
    check(r["recall"]["steps"] == 1200, "recall budget")
    modes = {"native"} if idea in (NEAR, GLOBAL) else {"native", "off", "uniform"}
    check(set(r["eval"]) == set(r["recall"]["eval"]) == modes, "intervention coverage")
    for mode in modes:
        scores = r["eval"][mode]
        check(set(scores) == {"256", "1024"}, "LM lengths")
        for s in scores.values():
            q, blocks = s["quarter_nll"], s["blocks"]
            check(len(q) == 4 and len(blocks) == 256 and all(0 < v < 100 for v in q+blocks)
                  and math.isclose(mean(blocks), mean(q[1:]), abs_tol=1e-10)
                  and math.isclose(math.exp(mean(q)), s["ppl"]), "LM scores")
        check(abs(scores["256"]["quarter_nll"][0]-scores["1024"]["quarter_nll"][0]) < .005,
              "prefix mismatch")
        recall = r["recall"]["eval"][mode]
        check(set(recall) == {"128", "256"}, "recall lengths")
        for e in recall.values():
            check(e["n_present"] == 1536 and e["n_missing"] == 512
                  and all(type(e[k]) is int and 0 <= e[k] <= (512 if k == "missing" else 1536)
                          for k in COUNTS), "recall counts")
            check(max(0, e["correct"]+e["swap_correct"]-1536) <= e["both"] <= min(
                e["correct"], e["swap_correct"], e["changed"]), "inconsistent paired answers")
            if idea == NEAR or mode == "off":
                check(e["both"] == e["changed"] == 0, "answer accessible outside receptive field")


def validate(d):
    env = d["env"]
    check(env["train_n"] == 117653899 and env["hold_n"] == 262145 and
          env["hold_sha256"] == "b64f81080fabd7c1d9d2a12d794c8f280b4bad5b48cdcc0364877358bb728db1",
          "different holdout")
    check(set(d["parity"]) == {m+"_"+p for m in ("proof", "mass") for p in ("ieee", "tf32")},
          "missing parity checks")
    for err in d["parity"].values():
        check(set(err) == {"out", "dx", "gate_w", "gate_b", "g0", "g1", "qkv.weight", "proj.weight"}
              and all(math.isfinite(x) and x >= 0 for x in err.values()), "invalid errors")
    order = [(seed, m) for i, seed in enumerate(SEEDS)
             for m in METHODS[2*i:]+METHODS[:2*i]]
    check([(r["seed"], r["idea"]) for r in d["runs"]] == order, "missing or misordered runs")
    groups = [{r["idea"]: r for r in d["runs"] if r["seed"] == s} for s in SEEDS]
    for task in ("lm", "recall"):
        digests = []
        for g in groups:
            h = {(r if task == "lm" else r["recall"])["shared_sha256"] for r in g.values()}
            check(len(h) == 1 and len(next(iter(h))) == 64, "unpaired initialization")
            digests.extend(h)
        check(len(set(digests)) == len(SEEDS), "repeated seed")
    for r in d["runs"]:
        validate_row(r)
    return groups


def paired(x, y):
    """x and y are lists of per-block losses for identical targets in each seed."""
    by_seed = [[a-b for a, b in zip(u, v)] for u, v in zip(x, y)]
    blocks = list(map(mean, zip(*by_seed)))
    return dict(**contrast(list(map(mean, x)), list(map(mean, y))),
                median_block=median(blocks), improved_blocks=sum(z < 0 for z in blocks))


def summarize(d):
    groups = validate(d)
    methods, blocks = {}, {}
    for m in METHODS:
        rows = [g[m] for g in groups]
        result = dict(val=describe([r["val"]["ppl"] for r in rows]),
                      tok_s=describe([r["tok_s"] for r in rows]), modes={})
        for mode in rows[0]["eval"]:
            scores = [r["eval"][mode] for r in rows]
            lm, recall = {}, {}
            for width in ("256", "1024"):
                xs = [s[width]["blocks"] for s in scores]
                blocks[m, mode, width] = xs
                lm[width] = dict(all_ppl=describe([s[width]["ppl"] for s in scores]),
                                 tail_ppl=describe([math.exp(mean(x)) for x in xs]))
            for length in ("128", "256"):
                tests = [r["recall"]["eval"][mode][length] for r in rows]
                recall[length] = {k: describe([e[k]/(512 if k == "missing" else 1536) for e in tests])
                                  for k in COUNTS}
            result["modes"][mode] = dict(lm=lm, recall=recall)
        result["continuous_minus_reset"] = paired(blocks[m, "native", "1024"], blocks[m, "native", "256"])
        if m in (FAR, MASS, DOT):
            result["interventions"] = {mode: paired(blocks[m, mode, "1024"], blocks[m, "native", "1024"])
                                       for mode in ("off", "uniform")}
        methods[m] = result
    effects = {m: paired(blocks[FAR, "native", "1024"], blocks[m, "native", "1024"])
               for m in METHODS[1:]}
    near_effects = {m: paired(blocks[m, "native", "1024"], blocks[NEAR, "native", "1024"])
                    for m in (FAR, MASS, DOT)}
    passes = all(effects[m]["wins"] == 3 for m in (NEAR, MASS, DOT)) and all(
        min(x["delta"]) > 0 for x in methods[FAR]["interventions"].values())
    return dict(seeds=list(SEEDS), methods=methods, far_minus_control_nll=effects,
                branch_minus_near_nll=near_effects, prioritize_far=passes, max_abs={k: max(x.values()) for k, x in d["parity"].items()})


def check_pairs(d, seeds=SEEDS, methods=METHODS):
    check(d["steps"] == 800 and [(r["seed"], r["idea"]) for r in d["runs"]] ==
          [(s, m) for s in seeds for m in methods], "incorrect positive control")
    hashes = set()
    for s in seeds:
        group = {r["shared_sha256"] for r in d["runs"] if r["seed"] == s}
        check(len(group) == 1, "unpaired positive control")
        hashes.update(group)
    check(len(hashes) == len(seeds), "duplicate seed")
    for r in d["runs"]:
        modes = {"native"} if r["idea"] in (NEAR, GLOBAL) else {"native", "off", "uniform"}
        check(set(r["eval"]) == modes, "missing positive control")
        for mode, records in r["eval"].items():
            check(set(records) == {"24", "72"}, "missing positive control length")
            for e in records.values():
                check(e["n"] == 1024 and all(type(e[k]) is int and 0 <= e[k] <= 1024 for k in COUNTS[:-1])
                      and max(0, e["correct"]+e["swap_correct"]-1024) <= e["both"] <= min(
                          e["correct"], e["swap_correct"], e["changed"]), "bad positive control scores")
                if r["idea"] == NEAR or mode == "off":
                    check(e["changed"] == 0, "positive control leakage")
    return {m: {mode: {t: describe([r["eval"][mode][t]["both"]/1024 for r in d["runs"]
                                   if r["idea"] == m]) for t in ("24", "72")}
                for mode in next(r for r in d["runs"] if r["idea"] == m)["eval"]} for m in methods}


def archive(root):
    data = summarize(json.loads((root/"far.json").read_text()))
    data["explicit_pairs"] = check_pairs(json.loads((root/"pairs.json").read_text()))
    seeds = (307, 503, 701, 907, 1213, 1601, 2203, 2801)
    confirmation = check_pairs(json.loads((root/"confirm.json").read_text()), seeds, (FAR, MASS))
    comparison = {}
    for length in ("24", "72"):
        far, mass = (confirmation[m]["native"][length]["values"] for m in (FAR, MASS))
        comparison[length] = dict(far_median=median(far), mass_median=median(mass),
                                  wins=sum(x > y for x, y in zip(far, mass)),
                                  ties=sum(x == y for x, y in zip(far, mass)))
    data["confirmation"] = dict(seeds=list(seeds), results=confirmation, far_vs_mass=comparison)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path, default=Path("research/kpa_far"))
    print(json.dumps(archive(p.parse_args().root), indent=2, allow_nan=False))
