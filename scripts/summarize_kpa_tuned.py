"""Verify all validation runs before selecting LR. Standard library only."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_budget import check, contrast
from scripts.summarize_kpa_depth import describe
from scripts.summarize_kpa_long import BASE, GATE, HASHES, KPA, MATCH, PARAMS

FULL = "KPA-FULL-ROPE"
METHODS = (KPA, GATE, FULL, MATCH, BASE)
PILOT = (2897, 6029)
FINAL = (859, 3371, 7187)
RATES = (.0006, .001, .0015)
HOLD_HASH = "7cb69fe873d952281510cef45fd34beef0de79fd41afae95ea058077608da494"


def order(i):
    i %= len(METHODS)
    return METHODS[i:] + METHODS[:i]


def valid_env(env):
    check(env["sha256"] == HASHES and env["train_n"] == 117121417, "incorrect corpus")
    check("RTX 5090" in env["gpu"], "incorrect device")
    return env["torch"], env["cuda"], env["triton"]


def score(row, n):
    check(row["tokens"] == n and 0 < row["loss"] < 25 and
          math.isclose(math.log(row["ppl"]), row["loss"], abs_tol=1e-10), "invalid evaluation")


def paired(rows, seed, methods, rates):
    check(tuple(r["idea"] for r in rows) == methods, "unexpected method or order")
    hashes = {r["shared_sha256"] for r in rows}
    gates = {r["gate_sha256"] for r in rows if r["idea"] in (MATCH, GATE)}
    check(len(hashes) == len(gates) == 1 and all(len(h) == 64 for h in hashes | gates),
          "unpaired weights")
    for r in rows:
        m = r["idea"]
        check(r["lr"] == rates[m] and r["seed"] == seed and
              r["params"] == PARAMS[KPA if m == FULL else m], "incorrect model or LR")
        check(0 < r["sec"] < math.inf and r["tokens"] == r["steps"]*16384, "invalid budget")
        if m == MATCH:
            check(0 <= r["max_gain_gap"] <= 2e-6, "calibration failed")
        if m == GATE:
            check(r["bias_range"] == [0., 0.], "nonzero default gate bias")
        score(r["val"], 246784)
    return hashes.pop(), gates.pop()


def select(records):
    check(len(records) == 3, "incomplete validation grid")
    check(len({valid_env(d["env"]) for d in records}) == 1, "different software")
    trials, fingerprints = {}, {}
    for i, (lr, d) in enumerate(zip(RATES, records)):
        env, rows = d["env"], d["runs"]
        check(env["lr"] == lr and env["index"] == i and env["seeds"] == list(PILOT)
              and env["steps"] == 2500 and len(rows) == 10, "incorrect validation protocol")
        for j, seed in enumerate(PILOT):
            group = rows[j*5:j*5+5]
            pair = paired(group, seed, order(2*i+j), dict.fromkeys(METHODS, lr))
            check(fingerprints.setdefault(seed, pair) == pair, "different weights across rates")
            for r in group:
                check(r["steps"] == 2500 and not {"hold", "test", "context"}.intersection(r),
                      "invalid validation result")
                trials[seed, r["idea"], lr] = r["val"]["loss"]
    check(len({p[0] for p in fingerprints.values()}) == 2, "duplicate pilot seed")
    levels, rates = {}, {}
    for m in METHODS:
        losses = {lr: [trials[s, m, lr] for s in PILOT] for lr in RATES}
        levels[m] = {str(lr): describe(xs) for lr, xs in losses.items()}
        rates[m] = min(RATES, key=lambda lr: (mean(losses[lr]), lr))
    return dict(seeds=list(PILOT), val_nll=levels, rates=rates)


def grid(root):
    return [json.loads((root/f"grid{i}.json").read_text()) for i in range(3)]


def validate_context(r):
    expected = {"reset", "plain", "window", "first", "fade"}
    if r["idea"] in (FULL, KPA):
        expected.update({"den", "both"})
    ctx = r["context"]
    check(set(ctx) == expected, "missing read control")
    reset = ctx["reset"]["quarter_nll"]
    check(abs(mean(reset)-r["hold"]["loss"]) < .005, "hold and split evaluation differ")
    for entry in ctx.values():
        q, tail = entry["quarter_nll"], entry["tail_nll"]
        check(entry["n"] == 65536 and len(q) == 4 and len(tail) == 128
              and all(0 < value < 100 for value in q+tail), "invalid read evaluation")
        check(abs(q[0]-reset[0]) < .005 and math.isclose(mean(q[1:]), mean(tail), abs_tol=1e-8),
              "changed prefix or inconsistent tail")


def validate_final(d, seed, rates, kernel):
    env = d["env"]
    valid_env(env)
    check(env["hold_sha256"] == HOLD_HASH and env["seed"] == seed and env["rates"] == rates
          and env["kernel"] == kernel and env["seconds"] == 1500, "different final protocol")
    rows = d["runs"]
    paired(rows, seed, order(2*FINAL.index(seed)), rates)
    for r in rows:
        validate_time(r)
    return {r["idea"]: r for r in rows}


def validate_time(r):
    check("test" not in r and r["tokens"] == r["steps"]*16384 and r["steps"] > 0
          and r["budget"] == 1500 and 1500 <= r["sec"] < 1502
          and math.isclose(r["tok_s"]*r["sec"], r["tokens"]), "wrong time or tokens")
    hist = r["history"]
    check([t[0] for t in hist] == list(range(200, r["steps"], 200))+[r["steps"]]
          and abs(hist[-1][1]-r["sec"]) <= .000051
          and all(0 < t[2] < 100 for t in hist)
          and all(a[1] < b[1] for a, b in zip(hist, hist[1:])), "invalid timing history")
    score(r["hold"], 262144)
    validate_context(r)


def context_summary(rows):
    readings = {}
    for key in rows[0]["context"]:
        parts = [r["context"][key] for r in rows]
        scores = [mean(p["tail_nll"]) for p in parts]
        reset = [r["context"]["reset"]["tail_nll"] for r in rows]
        readings[key] = dict(ppl=describe([math.exp(v) for v in scores]), nll=describe(scores),
                             vs_reset=contrast(scores, [mean(x) for x in reset]),
                             windows_better=[sum(a < b for a, b in zip(p["tail_nll"], ref))
                                             for p, ref in zip(parts, reset)],
                             quarter_nll=[mean(x) for x in zip(*(p["quarter_nll"] for p in parts))])
    return readings


def summarize(records, finals, kernel):
    rates = select(records)["rates"]
    check(len(finals) == 3 and len({valid_env(d["env"]) for d in finals}) == 1, "unpaired devices")
    groups = [validate_final(d, seed, rates, kernel) for d, seed in zip(finals, FINAL)]
    check(len({g[KPA]["shared_sha256"] for g in groups}) == 3, "duplicate final seed")
    check(not {g[KPA]["shared_sha256"] for g in groups}.intersection(
          r["shared_sha256"] for r in records[0]["runs"]), "reused pilot weights")
    methods = {}
    for m in METHODS:
        rows = [g[m] for g in groups]
        methods[m] = dict(lr=rates[m], val=describe([r["val"]["ppl"] for r in rows]),
                          hold=describe([r["hold"]["ppl"] for r in rows]),
                          tok_s=describe([r["tok_s"] for r in rows]),
                          seconds=describe([r["sec"] for r in rows]),
                          tokens=describe([r["tokens"] for r in rows]),
                          context=context_summary(rows))
    def deltas(key):
        return {m: contrast([g[KPA][key]["loss"] for g in groups],
                            [g[m][key]["loss"] for g in groups]) for m in METHODS[1:]}
    primary = deltas("hold")[GATE]
    return dict(seeds=list(FINAL), kernel=kernel, methods=methods, hold_nll=deltas("hold"),
                val_nll=deltas("val"), beats_gate=primary["wins"] == 3 and primary["mean"] <= -.02,
                trails_gate=all(x > 0 for x in primary["delta"]) and primary["mean"] >= .02)


def wall(root):
    return [json.loads((root/f"wall{seed}.json").read_text()) for seed in FINAL]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path("research/kpa_tuned"))
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    if args.final:
        result = summarize(grid(args.root), wall(args.root), json.loads((args.root/"kernel.json").read_text()))
    else:
        result = select(grid(args.root))
    print(json.dumps(result, indent=2, allow_nan=False))
