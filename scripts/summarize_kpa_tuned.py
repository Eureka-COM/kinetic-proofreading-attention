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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path("research/kpa_tuned"))
    print(json.dumps(select(grid(ap.parse_args().root)), indent=2, allow_nan=False))
