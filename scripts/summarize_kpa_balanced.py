"""Reproduce predeclared contrasts of the balanced timing replication."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_joint_precision import summarize as screen
from scripts.summarize_kpa_tuned import BASE, GATE, KPA, HASHES, PARAMS, check, contrast, describe, score

SEEDS = (2713, 5087, 7351, 9341)
SPANS, N, BUFFER, SECONDS = 16, 32768, 4096, 1500
LOW, HIGH = "KPA-1.0", "KPA-1.5"
RATES = {LOW: .001, HIGH: .0015, BASE: .001, GATE: .0006}


def order(seed, batch32=False):
    i = SEEDS.index(seed)
    if batch32:
        return [LOW, BASE] if i % 2 == 0 else [BASE, LOW]
    return [list(RATES)[(i+j)%4] for j in (0, 1, 3, 2)]


def validate_data(env):
    check(env["sha256"] == HASHES and "RTX 5090" in env["gpu"], "different data or device")
    check(env["train_n"] == 116466041 and env["valid_starts"] == 116457337 and
          env["hold_sha256"] == "b81cdfb449c5847745106883f07478b19541c370950484ee79d2d4720e4e52ce",
          "changed split")
    starts = [(2*i+1)*117121417//32-16384 for i in range(16)]
    check(env["spans"] == [[a, a+32769] for a in starts], "different held-out ranges")


def validate(d, seed, kernel, batch32=False):
    env = d["env"]
    validate_data(env)
    check(env["seconds"] == SECONDS and env["seed"] == seed and env["kernel"] == kernel,
          "changed experiment")
    check(env.get("microbatch", 8) == (32 if batch32 else 8), "different accumulation")
    rows = d["runs"]
    check([r["tag"] for r in rows] == order(seed, batch32), "incomplete or reordered trial")
    check(len({r["shared_sha256"] for r in rows}) == 1 and len(rows[0]["shared_sha256"]) == 64,
          "different initialization")
    by = {}
    for r in rows:
        t = r["tag"]
        m = KPA if t in (LOW, HIGH) else t
        check(r["idea"] == m and r["params"] == PARAMS[m] and r["lr"] == RATES[t] and
              r["seed"] == seed and r["kernel"] == (kernel if m == KPA else None),
              "wrong model")
        if m == GATE:
            check(r["bias_range"] == [0.,0.] and len(r["gate_sha256"]) == 64, "incorrect gate")
        check("test" not in r and len(r["holds"]) == SPANS, "unexpected split")
        score(r["val"], 246784)
        for v in r["holds"]:
            score(v, N)
        check(r["budget"] == SECONDS and SECONDS <= r["sec"] < SECONDS+2
              and r["tokens"] == 16384*r["steps"] and r["steps"] > 0
              and math.isclose(r["tokens"], r["tok_s"]*r["sec"]), "incorrect stopping time")
        h = r["history"]
        check([a[0] for a in h] == list(range(200, r["steps"], 200))+[r["steps"]]
              and abs(h[-1][1]-r["sec"]) < .000051 and all(0 < a[2] < 100 for a in h)
              and all(0 < a[1] < b[1] for a,b in zip(h, h[1:])), "invalid history")
        by[t] = r
    return by


def summarize(records, precision, batch32=False):
    kernel = screen(precision)["kernel"]
    check(len(records) == len(SEEDS) and len({tuple(d["env"][k] for k in ("torch","cuda","triton"))
                                             for d in records}) == 1, "different software or incomplete seeds")
    groups = [validate(d, s, kernel, batch32) for d,s in zip(records, SEEDS)]
    check(len({g[LOW]["shared_sha256"] for g in groups}) == len(SEEDS), "duplicate seed")
    summary, matrices = {}, {}
    for tag in (LOW, BASE) if batch32 else RATES:
        rows = [g[tag] for g in groups]
        matrix = [[h["loss"] for h in r["holds"]] for r in rows]
        matrices[tag] = matrix
        summary[tag] = dict(lr=RATES[tag], hold=describe([math.exp(mean(x)) for x in matrix]),
                            nll=describe([mean(x) for x in matrix]),
                            val=describe([r["val"]["ppl"] for r in rows]),
                            tok_s=describe([r["tok_s"] for r in rows]),
                            tokens=describe([r["tokens"] for r in rows]))
    pairs = {}
    comparisons = [(LOW, BASE)]
    if not batch32:
        comparisons.extend([(LOW, HIGH), (LOW, GATE), (HIGH, BASE), (HIGH, GATE)])
    for a, b in comparisons:
        hold = contrast(summary[a]["nll"]["values"], summary[b]["nll"]["values"])
        spans = [mean(x)-mean(y) for x,y in zip(zip(*matrices[a]), zip(*matrices[b]))]
        check(math.isclose(mean(spans), hold["mean"], abs_tol=1e-10), "span weighting")
        pairs[f"{a} - {b}"] = dict(hold=hold, span_delta=spans,
                                    span_wins=sum(x<0 for x in spans),
                                    val=contrast([g[a]["val"]["loss"] for g in groups],
                                                 [g[b]["val"]["loss"] for g in groups]),
                                    speed_ratio=describe([g[a]["tok_s"]/g[b]["tok_s"] for g in groups]))
    primary = pairs[f"{LOW} - {BASE}"]["hold"]
    outcome = "inconclusive"
    if max(primary["delta"]) < 0 and primary["mean"] <= -.01:
        outcome = "advantage"
    if min(primary["delta"]) > 0 and primary["mean"] >= .01:
        outcome = "trails"
    return dict(seeds=list(SEEDS), kernel=kernel, methods=summary, contrasts=pairs, outcome=outcome)


def load(root, stem="balanced"):
    return [json.loads((root/f"{stem}{s}.json").read_text()) for s in SEEDS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("research/kpa_balanced"))
    ap.add_argument("--screen", type=Path, default=Path("research/kpa_joint_precision/precision.json"))
    ap.add_argument("--batch32", action="store_true")
    args = ap.parse_args()
    result = summarize(load(args.root, "batch" if args.batch32 else "balanced"),
                       json.loads(args.screen.read_text()), args.batch32)
    print(json.dumps(result, indent=2, allow_nan=False))
