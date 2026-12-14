"""Check the long sequence follow-up independently of the training stack."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_balanced import N, SPANS, validate_data
from scripts.summarize_kpa_transport import (BASE, GATE, LR, PARAMS, SEEDS, STEPS as SHORT,
                                             check, contrast, describe, load as short_results, score)

LENGTH, STEPS = 8192, 384
LONG = ("base", "gate", "linear", "linear_prior", "hybrid")


def order(seed):
    i = SEEDS.index(seed)
    return [LONG[(i+j) % len(LONG)] for j in (0, 1, 4, 2, 3)]+["prior"]


def check_quarters(row, tokens):
    score(row, tokens)
    q = row["quarter"]
    check(len(q) == 4 and all(0 < x < 25 for x in q) and math.isclose(mean(q), row["loss"]),
          "inconsistent position losses")


def validate(record, seed, pilot):
    env = record["env"]
    validate_data(env)
    check(env["seed"] == seed and env["length"] == LENGTH and env["fla"] == "0.6.1"
          and env["long_starts"] == env["train_n"]-(SPANS+1)*LENGTH, "different context setup")
    probe = env["probe"]
    check(len(probe["relative_l2"]) == 5 and probe["state"] == [2, 3, 64, 64]
          and probe["dtype"] == "torch.float32" and probe["bytes_per_head"] == 16384
          and all(0 <= x < .03 for x in [*probe["relative_l2"], probe["split_l2"]]), "FLA precision")
    rows = record["runs"]
    check([r["mode"] for r in rows] == order(seed), "missing or reordered context trial")
    ref = next(r for r in pilot["runs"] if r["mode"] == "transport")
    check(len({r["rng"] for r in rows[:-1]}) == 1 and len(rows[0]["rng"]) == 64 and
          rows[-1]["rng"] == ref["rng"] != rows[0]["rng"], "unpaired streams")
    for r in rows:
        short = r["mode"] == "prior"
        m = BASE if r["mode"] == "base" else GATE
        check(r["idea"] == m and r["shared_sha256"] == ref["shared_sha256"]
              and r["seed"] == seed and r["params"] == PARAMS[m] and r["lr"] == LR,
              "model mismatch")
        if m == GATE:
            check(r["gate_sha256"] == ref["gate_sha256"] and r["bias_range"] == [0., 0.], "gate mismatch")
        steps = SHORT if short else STEPS
        check(r["steps"] == steps and r["length"] == (512 if short else LENGTH)
              and r["tokens"] == steps*16384 and 0 < r["sec"] < math.inf
              and math.isclose(r["tokens"], r["sec"]*r["tok_s"]), "bad budget")
        h = r["history"]
        check([x[0] for x in h] == list(range(128, steps+1, 128))
              and all(0 < x[1] < 100 and 0 < x[2] <= r["sec"] for x in h)
              and all(a[2] < b[2] for a, b in zip(h, h[1:])), "bad learning curve")
        check("test" not in r and len(r["holds"]) == SPANS, "wrong split")
        if short:
            score(r["val"], 246784)
            for a in r["holds"]:
                score(a, N)
        else:
            check_quarters(r["val"], 245760)
            check(len(r["reset"]) == SPANS, "wrong reset count")
            for a, b in zip(r["holds"], r["reset"]):
                check_quarters(a, N)
                score(b, N)
    return {r["mode"]: r for r in rows}


def nll(r, split="holds"):
    return mean(a["loss"] for a in r[split])


def load(root):
    short_results(root)
    records = [json.loads((root/f"context{s}.json").read_text()) for s in SEEDS]
    check(len({tuple(d["env"][k] for k in ("torch", "cuda", "triton")) for d in records}) == 1,
          "different software")
    pilots = [json.loads((root/f"transport{s}.json").read_text()) for s in SEEDS]
    groups = [validate(r, s, p) for r, s, p in zip(records, SEEDS, pilots)]
    check(len({g["base"]["rng"] for g in groups}) == len(SEEDS), "duplicated long streams")
    methods = {}
    for mode in LONG:
        rows = [g[mode] for g in groups]
        losses = [nll(r) for r in rows]
        methods[mode] = dict(nll=describe(losses), hold_ppl=describe([math.exp(x) for x in losses]),
                             val_ppl=describe([r["val"]["ppl"] for r in rows]),
                             tok_s=describe([r["tok_s"] for r in rows]),
                             quarter=[mean(h["quarter"][i] for r in rows for h in r["holds"]) for i in range(4)],
                             long_minus_reset=contrast(losses, [nll(r, "reset") for r in rows]),
                             vs_gate=contrast(losses, [nll(g["gate"]) for g in groups]),
                             speed_vs_base=describe([g[mode]["tok_s"]/g["base"]["tok_s"] for g in groups]),
                             speed_vs_gate=describe([g[mode]["tok_s"]/g["gate"]["tok_s"] for g in groups]))
    prior = [nll(g["prior"]) for g in groups]
    full = [nll(next(r for r in p["runs"] if r["mode"] == "transport")) for p in pilots]
    short = contrast(full, prior)
    linear = contrast(methods["linear"]["nll"]["values"], methods["linear_prior"]["nll"]["values"])
    return dict(seeds=list(SEEDS), methods=methods, short_prior_hold_ppl=describe([math.exp(x) for x in prior]),
                transport_minus_prior=short, linear_minus_prior=linear,
                burden_advantage=dict(short=short["mean"] <= -.005, linear=linear["mean"] <= -.005))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("research/kpa_transport"))
    print(json.dumps(load(p.parse_args().root), indent=2, allow_nan=False))
