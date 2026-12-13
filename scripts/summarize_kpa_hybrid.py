"""Check the placement study and apply the preregistered validation cutoff."""
import argparse
import json
import math
from pathlib import Path

from scripts.summarize_kpa_budget import check, contrast
from scripts.summarize_kpa_tuned import GATE, HASHES, describe, score

PART, LOW, HIGH = "GATE-PARTIAL", "KPA-LOW4", "KPA-HIGH4"
METHODS = (GATE, LOW, PART, HIGH)
RATES = (.0006, .001)
PILOT, FINAL = 8751, (1163, 4229, 9011)


def validate(d, seed, jobs):
    env = d["env"]
    seconds = 420 if seed == PILOT else 1500
    check(env["train_n"] == 116855176 and env["seed"] == seed and env["sha256"] == HASHES
          and env["seconds"] == seconds and "RTX 5090" in env["gpu"], "different protocol")
    rows = d["runs"]
    check([(r["idea"], r["lr"]) for r in rows] == jobs, "incomplete placement study")
    for k in ("gate_sha256", "shared_sha256"):
        check(len({r[k] for r in rows}) == 1 and len(rows[0][k]) == 64, "different initialization")
    for r in rows:
        m = r["idea"]
        layers = list(range(4)) if m == LOW else list(range(8, 12)) if m == HIGH else []
        check(r["seed"] == seed and r["layers"] == layers and
              r["params"] == 123661968-len(layers)*(9228-72), "wrong topology")
        check(r["budget"] == seconds and seconds <= r["sec"] < seconds+2
              and r["steps"]*16384 == r["tokens"] and math.isclose(r["tok_s"]*r["sec"], r["tokens"])
              and r["history"][-1][0] == r["steps"], "wrong timing")
        check(("hold" in r) == (seed != PILOT) and "test" not in r, "wrong split")
        score(r["val"], 246784)
        if seed != PILOT:
            score(r["hold"], 262144)
    return rows


def choose(d):
    jobs = [(m, lr) for i, lr in enumerate(RATES) for m in METHODS[2*i:]+METHODS[:2*i]]
    rows = validate(d, PILOT, jobs)
    best = {m: min((r for r in rows if r["idea"] == m), key=lambda r: (r["val"]["loss"], r["lr"]))
            for m in METHODS}
    loss = {k: r["val"]["loss"] for k, r in best.items()}
    winner = min((LOW, HIGH), key=loss.get)
    gap = loss[winner]-min(loss[GATE], loss[PART])
    return {"winner": winner, "rates": {k: r["lr"] for k, r in best.items()},
            "nll": loss, "gap": gap, "continue": gap <= .015}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_hybrid"))
    args = ap.parse_args()
    print(json.dumps(choose(json.loads((args.root/"mix8751.json").read_text())), indent=2, allow_nan=False))
