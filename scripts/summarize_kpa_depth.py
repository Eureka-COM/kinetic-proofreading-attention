"""Validate paired training, context and fixed-weight intervention records on CPU."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from scripts.summarize_kpa_budget import check, contrast

SEEDS = (73, 401, 8191)
NORM, BASE, TANGENT, GATE, FULL = METHODS = (
    "KPA-NORM", "BASELINE", "KPA-TANGENT", "ABL-104-GATE", "KPA-NORM-FULL")
PARAMS = dict(zip(METHODS, (123552096, 123551232, 123551808, 123661968, 123552096)))
STEPS = (512, 1280, 2048, 2816)
REPLACE = ("mean", "shift", "early", "middle", "late")


def norm_bound(position):
    """Three nested applications of AM-GM to the reciprocal gain."""
    b = math.log(2.)
    return (position * b * (b+1e-4)**7 / 2**14)**.125


def score(row, n):
    check(row["tokens"] == n and 0 < row["loss"] < 20 and row["ppl"] >= 1
          and abs(math.log(row["ppl"]) - row["loss"]) < .0001, "invalid evaluation")


def validate(d, seed):
    env = d["env"]
    check(env["seed"] == seed and env["steps"] == STEPS[-1] and env["lr"] == .001, "wrong protocol")
    check(set(env["sha256"]) == {"train", "val", "test"} and
          all(len(v) == 64 for v in env["sha256"].values()), "missing split hashes")
    k = 2 * SEEDS.index(seed)
    rows = d["runs"]
    check(tuple(r["idea"] for r in rows) == METHODS[k:]+METHODS[:k], "incomplete or reordered trial")
    check(len({r["shared_sha256"] for r in rows}) == 1 and len(rows[0]["shared_sha256"]) == 64,
          "unpaired initialization")
    for r in rows:
        m = r["idea"]
        check(r["seed"] == seed and r["params"] == PARAMS[m] and r["lr"] == env["lr"]
              and r["steps"] == STEPS[-1] and r["tokens"] == STEPS[-1]*16384
              and math.isclose(r["tok_s"]*r["sec"], r["tokens"]), "invalid training budget")
        check(tuple(p["step"] for p in r["curve"]) == STEPS, "missing validation point")
        elapsed = 0
        for point in r["curve"]:
            score(point["val"], 246784)
            check(elapsed < point["sec"] <= r["sec"], "incorrect elapsed time")
            elapsed = point["sec"]
        check(elapsed == r["sec"], "inconsistent final time")
        score(r["test"], 283136)
        ctx = r["context"]
        check(set(ctx) == {"512", "2048"}, "missing context control")
        for x in ctx.values():
            check(x["n"] == 70656 and len(x["quarter_nll"]) == 4
                  and all(0 < v < 100 for v in x["quarter_nll"]), "invalid context sample")
        check(abs(ctx["512"]["quarter_nll"][0] - ctx["2048"]["quarter_nll"][0]) < .005,
              "first quarter mismatch")
        check(("probe" in r) == (m in (NORM, FULL)), "unexpected intervention coverage")
        if "probe" in r:
            probe = r["probe"]
            check(set(probe["scores"]) == {"reference", *REPLACE} and len(probe["stats"]) == 12,
                  "incomplete intervention")
            for x in probe["scores"].values():
                score(x, 65536)
            for x in probe["stats"]:
                check(0 < x["mean"] <= norm_bound(512) and x["above_one"] == 0
                      and 0 <= x["rms_deviation"] <= x["std"]+1e-6 <= .451
                      and len(x["positive"]) == 3 and all(0 <= p <= 1 for p in x["positive"]),
                      "invalid layer statistics")
    return {r["idea"]: r for r in rows}


def describe(values):
    return dict(values=values, mean=mean(values), sd=stdev(values))


def context(rows):
    nll = {w: [r["context"][w]["quarter_nll"] for r in rows] for w in ("512", "2048")}
    short, long = nll["512"], nll["2048"]
    tail = {w: [mean(q[1:]) for q in seq] for w, seq in nll.items()}
    return dict(ppl={w: describe([math.exp(x) for x in seq]) for w, seq in tail.items()},
                nll_change=contrast(tail["2048"], tail["512"]),
                quarters=[contrast([q[i] for q in long], [q[i] for q in short]) for i in range(4)])


def probe(rows):
    scores = [r["probe"]["scores"] for r in rows]
    ref = [s["reference"]["loss"] for s in scores]
    effects = {k: contrast([s[k]["loss"] for s in scores], ref) for k in REPLACE}
    layers = []
    for group in zip(*(r["probe"]["stats"] for r in rows)):
        layer = {k: mean(x[k] for x in group) for k in ("mean", "std", "rms_deviation")}
        layer["positive"] = list(map(mean, zip(*(x["positive"] for x in group))))
        layers.append(layer)
    return dict(nll_change=effects, layers=layers)


def summarize(ds):
    check(len(ds) == len(SEEDS) and all(d["env"]["sha256"] == ds[0]["env"]["sha256"] for d in ds),
          "incomplete trial or different corpora")
    groups = [validate(d, s) for d, s in zip(ds, SEEDS)]
    check(len({g[NORM]["shared_sha256"] for g in groups}) == len(SEEDS), "repeated initialization")
    report = {}
    for m in METHODS:
        rows = [g[m] for g in groups]
        report[m] = dict(test=describe([r["test"]["ppl"] for r in rows]),
                         tok_s=describe([r["tok_s"] for r in rows]),
                         val={str(step): describe([r["curve"][i]["val"]["ppl"] for r in rows])
                              for i, step in enumerate(STEPS)}, context=context(rows))
        if m in (NORM, FULL):
            report[m]["probe"] = probe(rows)
    pairs = [(NORM, m) for m in METHODS[1:]] + [(FULL, BASE), (FULL, GATE), (TANGENT, GATE)]
    paired = {a+" - "+b: contrast(report[a]["test"]["values"], report[b]["test"]["values"])
              for a, b in pairs}
    return dict(seeds=list(SEEDS), methods=report, test_ppl_differences=paired)


def kernel(d):
    required = {f"torch.{dtype}_{t}" for dtype in ("float32", "bfloat16") for t in (1, 73, 512)}
    check(set(d["parity"]) == required, "missing kernel checks")
    for row in d["parity"].values():
        check(set(row) == {"out", "dx", "g0", "g1", "qkv.weight", "proj.weight"}
              and all(math.isfinite(v) and v >= 0 for v in row.values()), "invalid kernel errors")
    errors = {k: max(max(x.values()) for tag, x in d["parity"].items() if tag.startswith("torch."+k))
              for k in ("float32", "bfloat16")}
    check([row["length"] for row in d["timing"]] == [512, 2048], "incomplete timing")
    timing = {}
    for r in d["timing"]:
        check(r["idea"] == TANGENT, "wrong kernel")
        speed = r["tok_s"]
        for impl in ("eager", "fused"):
            times = r["ms"][impl]
            check(len(times) == 6 and all(0 < v < math.inf for v in times)
                  and math.isclose(speed[impl], 16384000 / median(times)), "invalid timing")
        timing[str(r["length"])] = dict(**speed, ratio=speed["fused"]/speed["eager"])
    return dict(max_abs=errors, tok_s=timing)


def extension(d, hashes):
    """Validate the exploratory 33M validation runs separately from the 125M test."""
    methods = (NORM, FULL, BASE)
    modes = ("reset", "plain", "interpolate", "window", "anchor")
    check(d["env"]["sha256"] == {s: hashes[s] for s in ("train", "val")}, "mismatched splits")
    expected = [(s, m) for i, s in enumerate(SEEDS) for m in methods[i:]+methods[:i]]
    check([(r["seed"], r["idea"]) for r in d["runs"]] == expected, "incomplete context trial")
    digests = set()
    for seed in SEEDS:
        group = {r["shared_sha256"] for r in d["runs"] if r["seed"] == seed}
        check(len(group) == 1 and len(next(iter(group))) == 64, "unpaired 33M weights")
        digests.update(group)
    check(len(digests) == 3, "repeated 33M initialization")
    result = {}
    for m in methods:
        keys = modes if m == BASE else modes + ("cap", "window_cap")
        losses = {k: [] for k in keys}
        for r in d["runs"]:
            if r["idea"] != m:
                continue
            check(r["params"] == (33460992 if m == BASE else 33461280) and r["lr"] == .0018
                  and r["steps"] == 1024 and r["tokens"] == 1024*8192, "invalid 33M budget")
            check(set(r["val"]) == set(keys), "missing context control")
            first = r["val"]["reset"]["quarter_nll"][0]
            for k, x in r["val"].items():
                q = x["quarter_nll"]
                check(len(q) == 4 and x["n"] == 61696 and all(0 < v < 100 for v in q),
                      "invalid validation quarters")
                check(k == "interpolate" or abs(q[0]-first) < .005, "invalid preserved prefix")
                losses[k].append(mean(q[1:]))
        result[m] = {k: dict(ppl=describe([math.exp(v) for v in xs]),
                             versus_reset=contrast(xs, losses["reset"]),
                             versus_plain=contrast(xs, losses["plain"])) for k, xs in losses.items()}
    return result


def load(root):
    return [json.loads((root / f"depth{s}.json").read_text()) for s in SEEDS]


def archive(root):
    ds = load(root)
    return dict(**summarize(ds), kernel=kernel(json.loads((root / "tangent.json").read_text())),
                validation_33m=extension(json.loads((root / "context.json").read_text()),
                                         ds[0]["env"]["sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_depth"))
    print(json.dumps(archive(parser.parse_args().root), indent=2, allow_nan=False))
