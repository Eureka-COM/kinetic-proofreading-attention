"""Reproduce the long-run comparisons from archived JSON, without GPU or PyTorch."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from scripts.summarize_kpa_budget import check, contrast
from scripts.summarize_kpa_depth import describe, score

SEEDS = (317, 1543, 4517)
KPA, GATE, MASS, MATCH, BASE = METHODS = (
    "KPA-MATCHED", "ABL-104-GATE", "KPA-DOT-MASS", "GATE-CAL", "BASELINE")
PARAMS = dict(zip(METHODS, (123552096, 123661968, 123552096, 123661968, 123551232)))
BUDGETS = (2500, 6104, 9766)
FORKS = (2250, 5494, 8789)
STEPS = sorted([*range(500, FORKS[-1], 500), *FORKS])
WALL = (360, 900, 1320)
HASHES = dict(train="cb1df18492271788f6454771844e48bc18dee6330242a90037fac01a2e15befa",
              val="234a84c027a8bf874c556f7f9340509741396f80acdf26a6e60853df4ddb998b")


def flatten(x):
    check(len(x) == 12 and all(len(layer) == 12 for layer in x), "expected 12x12")
    return [v for layer in x for v in layer]


def check_profile(prof):
    check(set(prof["parity"]) == {"ieee", "tf32"}, "missing parity")
    for errors in prof["parity"].values():
        check(set(errors) == {"out", "dq0", "dk0", "dqm", "dkm", "dv", "dg0", "dg1"}
              and all(0 <= x < math.inf for x in errors.values()), "missing gradients")
    for name, keys, n in (("timings_ms", {"core", "cast_core", "contiguous"}, 6),
                          ("events_ms", {"all", "cast", "pack", "fwd", "dq", "dkv"}, 25)):
        check(set(prof[name]) == keys and all(len(xs) == n and all(0 < x < math.inf for x in xs)
                                              for xs in prof[name].values()), "invalid timings")


def validate(d, seed):
    env = d["env"]
    check(env["seed"] == seed and env["budgets"] == list(BUDGETS)
          and env["warmup"] == 200 and env["lr"] == .001, "different budget")
    check(env["train_n"] == 117387658 and env["hold_n"] == 262145 and env["sha256"] == HASHES
          and env["hold_sha256"] == "feef8cd666c37eb47db271f9c4926fdd596d418ba0ce2a3ac1694d4cae6fbbcd",
          "different corpus")
    check_profile(d["profile"])
    i = SEEDS.index(seed)*2
    rows = d["runs"]
    check(tuple(r["idea"] for r in rows) == METHODS[i:]+METHODS[:i], "missing or reordered runs")
    check(len({r["shared_sha256"] for r in rows}) == 1 and len(rows[0]["shared_sha256"]) == 64,
          "unpaired weights")
    by = {r["idea"]: r for r in rows}
    check(by[MATCH]["gate_sha256"] == by[GATE]["gate_sha256"] and
          len(by[MATCH]["gate_sha256"]) == 64, "unpaired gate")
    target = flatten(d["target"])
    check(all(0 < v < 1 for v in target) and all(abs(x-y) <= 2e-6
          for x, y in zip(target, flatten(by[MATCH]["gate"]["gain"]))), "unmatched gate")
    check(all(v == 0 for v in flatten(by[GATE]["gate"]["bias"])) and
          all(math.isfinite(v) for v in flatten(by[MATCH]["gate"]["bias"])) and
          all(0 < v < 1 for v in flatten(by[GATE]["gate"]["gain"])), "gate calibration")
    for row in rows:
        check(row["seed"] == seed and row["lr"] == env["lr"] and
              row["params"] == PARAMS[row["idea"]], "invalid model")
        curve = row["curve"]
        check([r["step"] for r in curve] == STEPS, "incomplete curve")
        sec = {p["step"]: p["sec"] for p in curve}
        expected = [t for t in WALL if t <= curve[-1]["sec"]]
        check([r["budget"] for r in row["wall"]] == expected, "missing timed measurement")
        for p in row["wall"]:
            check(p["budget"] <= p["sec"] and (p["step"] % 16 == 0 or p["step"] in STEPS)
                  and 0 < p["step"] <= FORKS[-1], "wrong deadline")
            check(sec.setdefault(p["step"], p["sec"]) == p["sec"], "two clocks")
        for p in curve+row["wall"]:
            score(p["val"], 246784)
        times = [0.] + [sec[step] for step in sorted(sec)]
        check(all(a < b < math.inf for a, b in zip(times, times[1:])), "nonmonotone time")
        check(tuple(p["step"] for p in row["endpoints"]) == BUDGETS, "missing endpoint")
        for start, p in zip(FORKS, row["endpoints"]):
            check(p["tokens"] == p["step"]*16384 and sec[start] < p["sec"] < math.inf
                  and math.isclose(p["tok_s"] * p["sec"], p["tokens"]), "bad endpoint")
            score(p["val"], 246784)
            score(p["hold"], 262144)
            ctx = p["context"]
            check(set(ctx) == {"512", "2048"}, "context coverage")
            for x in ctx.values():
                q = x["quarter_nll"]
                check(x["n"] == 65536 and len(q) == 4 and all(0 < v < 100 for v in q),
                      "context scores")
            a, b = (ctx[k]["quarter_nll"] for k in ("512", "2048"))
            check(abs(a[0]-b[0]) < .005 and abs(mean(a)-p["hold"]["loss"]) < .005,
                  "prefix or reset mismatch")
    return by


def effects(loss):
    out = {m: contrast(loss[KPA], loss[m]) for m in METHODS[1:]}
    out["calibrated_minus_default"] = contrast(loss[MATCH], loss[GATE])
    return out


def summarize(data):
    check(len(data) == len(SEEDS), "expected three seeds")
    groups = [validate(d, s) for d, s in zip(data, SEEDS)]
    check(len({g[KPA]["shared_sha256"] for g in groups}) == 3, "duplicate seed")
    summary = dict(seeds=list(SEEDS), calibration={}, endpoints={}, wall={}, profile={})
    for m in (GATE, MATCH):
        summary["calibration"][m] = describe([mean(flatten(g[m]["gate"]["gain"])) for g in groups])
    summary["calibration"][KPA] = describe([mean(flatten(d["target"])) for d in data])
    for j, end in enumerate(BUDGETS):
        methods, loss, long_loss = {}, {}, {}
        for m in METHODS:
            ps = [g[m]["endpoints"][j] for g in groups]
            loss[m] = [p["hold"]["loss"] for p in ps]
            context = {k: [mean(p["context"][k]["quarter_nll"][1:]) for p in ps]
                       for k in ("512", "2048")}
            long_loss[m] = context["2048"]
            methods[m] = dict(hold=describe([p["hold"]["ppl"] for p in ps]),
                              val=describe([p["val"]["ppl"] for p in ps]),
                              tok_s=describe([p["tok_s"] for p in ps]),
                              seconds=describe([p["sec"] for p in ps]),
                              tail={k: describe([math.exp(v) for v in xs]) for k, xs in context.items()})
        summary["endpoints"][str(end)] = dict(tokens=end*16384, methods=methods,
            hold_nll=effects(loss), long_nll=effects(long_loss))
    for j, t in enumerate(WALL):
        methods, loss = {}, {}
        for m in METHODS:
            ps = [g[m]["wall"][j] for g in groups if len(g[m]["wall"]) > j]
            if len(ps) == len(SEEDS):
                methods[m] = dict(val=describe([p["val"]["ppl"] for p in ps]),
                                  seconds=describe([p["sec"] for p in ps]),
                                  tokens=describe([p["step"]*16384 for p in ps]))
                loss[m] = [p["val"]["loss"] for p in ps]
        summary["wall"][str(t)] = dict(methods=methods, val_nll=effects(loss) if len(methods)==5 else None)
    prof = summary["profile"]
    for key in ("timings_ms", "events_ms"):
        prof[key] = {k: describe([median(d["profile"][key][k]) for d in data])
                     for k in data[0]["profile"][key]}
    prof["max_abs"] = {k: max(max(d["profile"]["parity"][k].values()) for d in data)
                       for k in ("ieee", "tf32")}
    primary = summary["endpoints"][str(BUDGETS[-1])]["hold_nll"]
    summary["prioritize_kernel"] = (all(primary[m]["wins"] == 3 for m in METHODS[1:])
                                    and primary[MATCH]["mean"] <= -.04 and primary[MASS]["mean"] <= -.02)
    return summary


def load(root):
    return [json.loads((root/f"long{s}.json").read_text()) for s in SEEDS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path("research/kpa_long"))
    print(json.dumps(summarize(load(ap.parse_args().root)), indent=2, allow_nan=False))
