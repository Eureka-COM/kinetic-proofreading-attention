"""Recompute all factorial contrasts and block diagnostics with the standard library."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from scripts.summarize_kpa_budget import check, contrast
from scripts.summarize_kpa_depth import STEPS, describe, score

SEEDS = (19, 653, 2027)
BOTH, GATE, FULL, TOP, PART = METHODS = (
    "KPA-TANGENT-FULL-TOP4", "ABL-104-GATE", "KPA-TANGENT-FULL", "KPA-TANGENT-TOP4", "KPA-TANGENT")
READS = ("reset", "plain", "window", "first", "second")


def validate(d, seed):
    env, rows = d["env"], d["runs"]
    check(env["seed"] == seed and env["steps"] == STEPS[-1] and env["lr"] == .001, "wrong protocol")
    check(set(env["sha256"]) == {"train", "val", "test"} and
          all(len(s) == 64 for s in env["sha256"].values()), "missing data hashes")
    i = 2*SEEDS.index(seed)
    check(tuple(r["idea"] for r in rows) == METHODS[i:]+METHODS[:i], "incomplete or reordered runs")
    check(len({r["shared_sha256"] for r in rows}) == 1 and len(rows[0]["shared_sha256"]) == 64,
          "unpaired weights")
    for row in rows:
        m = row["idea"]
        start = 9 if m in (TOP, BOTH) else 1
        layers = [] if m == GATE else list(range(start, 13))
        params = 123661968 if m == GATE else 123551232 + 48*len(layers)
        check(row["params"] == params and row["fused_layers"] == layers and
              row["rotary_dims"] == [16 if m in (PART, TOP) else 64]*12, "incorrect architecture")
        check(row["seed"] == seed and row["lr"] == env["lr"] and row["steps"] == STEPS[-1]
              and row["tokens"] == STEPS[-1]*16384 and 0 < row["peak_mb"] < math.inf
              and math.isclose(row["sec"]*row["tok_s"], row["tokens"]), "incorrect budget")
        check(tuple(p["step"] for p in row["curve"]) == STEPS, "incomplete learning curve")
        last = 0.
        for p in row["curve"]:
            score(p["val"], 246784)
            check(last < p["sec"] <= row["sec"], "invalid timing")
            last = p["sec"]
        check(last == row["sec"], "incorrect training time")
        score(row["test"], 283136)
        c = row["context"]
        check(set(c) == set(READS), "missing read intervention")
        for x in c.values():
            q, tail = x["quarter_nll"], x["tail_nll"]
            check(x["n"] == 70656 and len(q) == 4 and len(tail) == 138
                  and all(0 < v < 100 for v in q+tail)
                  and math.isclose(mean(tail), mean(q[1:]), abs_tol=1e-10), "invalid block losses")
            check(abs(q[0]-c["reset"]["quarter_nll"][0]) < .005, "prefix changed")
    return {r["idea"]: r for r in rows}


def effects(values):
    """Input maps methods to paired seed losses. Negative differences favor the first."""
    out = {k: contrast(values[a], values[b]) for k, a, b in (
        ("full_all", FULL, PART), ("full_top", BOTH, TOP),
        ("top_partial", TOP, PART), ("top_full", BOTH, FULL),
        ("combined_vs_original", BOTH, PART), ("combined_vs_gate", BOTH, GATE),
        ("full_vs_gate", FULL, GATE))}
    out["interaction"] = contrast(out["top_full"]["delta"], out["top_partial"]["delta"])
    return out


def block_effect(xs, ys):
    """Compare equal-target losses within each seed, then average across training seeds."""
    diffs = [[a-b for a, b in zip(x, y)] for x, y in zip(xs, ys)]
    by_block = list(map(mean, zip(*diffs)))
    return dict(paired=contrast(list(map(mean, xs)), list(map(mean, ys))),
                improved_by_seed=[sum(v < 0 for v in ds) for ds in diffs],
                improved_blocks=sum(v < 0 for v in by_block), median_delta=median(by_block))


def summarize(data):
    check(len(data) == len(SEEDS) and all(d["env"]["sha256"] == data[0]["env"]["sha256"]
                                         for d in data), "missing seed or inconsistent data")
    groups = [validate(d, s) for d, s in zip(data, SEEDS)]
    check(len({g[GATE]["shared_sha256"] for g in groups}) == len(SEEDS), "repeated initialization")
    methods = {}
    losses = {}
    for m in METHODS:
        rows = [g[m] for g in groups]
        scores = {k: [r["context"][k]["tail_nll"] for r in rows] for k in READS}
        losses[m] = scores
        methods[m] = dict(test=describe([r["test"]["ppl"] for r in rows]),
            val={str(step): describe([r["curve"][i]["val"]["ppl"] for r in rows])
                 for i, step in enumerate(STEPS)},
            tok_s=describe([r["tok_s"] for r in rows]), peak_mb=max(r["peak_mb"] for r in rows),
            steady_tok_s=describe([16384*(r["steps"]-r["curve"][0]["step"]) /
                                   (r["sec"]-r["curve"][0]["sec"]) for r in rows]),
            quarter_effects={a+"_vs_"+b: [
                contrast([r["context"][a]["quarter_nll"][i] for r in rows],
                         [r["context"][b]["quarter_nll"][i] for r in rows])
                for i in range(4)] for a, b in (
                    ("plain", "reset"), ("window", "reset"), ("first", "window"), ("second", "window"))},
            tail_ppl={k: describe([math.exp(mean(xs)) for xs in all_seeds])
                      for k, all_seeds in scores.items()},
            read_effects={a+"_vs_"+b: block_effect(scores[a], scores[b]) for a, b in (
                ("plain", "reset"), ("window", "reset"), ("window", "plain"),
                ("first", "window"), ("second", "window"), ("first", "second"))})
    nll = {k: effects({m: list(map(mean, losses[m][k])) for m in METHODS}) for k in READS}
    nll["test"] = effects({m: [g[m]["test"]["loss"] for g in groups] for m in METHODS})
    return dict(seeds=list(SEEDS), methods=methods, nll_effects=nll,
                test_ppl_effects=effects({m: methods[m]["test"]["values"] for m in METHODS}),
                vs_gate={k: {m: block_effect(losses[m][k], losses[GATE][k])
                             for m in (FULL, BOTH, PART, TOP)} for k in ("plain", "window")})


def load(root):
    return [json.loads((root/f"placement{s}.json").read_text()) for s in SEEDS]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_placement"))
    print(json.dumps(summarize(load(p.parse_args().root)), indent=2, allow_nan=False))
