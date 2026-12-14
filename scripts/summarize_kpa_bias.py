"""Check the balanced initial-bias experiment independently of the GPU stack."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_balanced import N, SPANS, BUFFER, validate_data
from scripts.summarize_kpa_context import check_quarters
from scripts.summarize_kpa_triad import COUNTS, PATTERNS, budget, nll, valid_hash
from scripts.summarize_kpa_triad_long import flat, validate as prior
from scripts.summarize_kpa_tuned import check, contrast, describe

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_bias"
SEEDS = (1987, 4271, 8179, 3059, 6217, 10513)
ARMS = ("kinetic", "calibrated", "zero", "shared", "zero_low", "shared_low")
PAIRS = (("shared", "calibrated"), ("shared", "zero"), ("shared_low", "zero_low"),
         ("zero_low", "zero"), ("shared_low", "shared"), ("zero_low", "calibrated"),
         ("kinetic", "shared"), ("kinetic", "calibrated"), ("kinetic", "zero"),
         ("calibrated", "zero"), ("kinetic", "shared_low"), ("kinetic", "zero_low"))
EXTRA_HASH = "9e67dcf26d9abbfc55f2a1389d88f280948720899cde4d5d47069ded3e8edd00"


def validate_env(env, seed, *, lower=False):
    validate_data(env)
    fresh = seed in SEEDS[3:]
    manifest = hashlib.sha256((ROOT/("low.sha256" if lower else "env.sha256")).read_bytes()).hexdigest()
    check(env["seed"] == seed and env["length"] == 8192 and env["source_sha256"] == manifest
          and env["fla"] == "0.6.1" and len(env["probe"]) == 4
          and all(0 <= x < .02 for x in env["probe"]), "setup or direct kernel probe")
    expected = [(4*j+1)*117121417//64-N//2 for j in range(SPANS)] if fresh else []
    check(env.get("extra_spans", []) == [[i, i+N+1] for i in expected] and
          env.get("extra_sha256") == (EXTRA_HASH if fresh else None), "new hold mismatch")
    n = env["train_n"]-len(expected)*(2*BUFFER+N+1)
    check(env["active_train_n"] == n and env["long_starts"] == n-(SPANS+len(expected)+1)*8192,
          "wrong start count")


def validate_row(row, env, mode, *, lower=False):
    kind = "kinetic" if mode == "kinetic" else "gated"
    peak = .0006 if lower or mode.endswith("_low") else .001
    check(row["mode"] == mode and row["seed"] == env["seed"] and row["lr"] == peak and
          row["params"] == COUNTS[kind] and row["layers"] == PATTERNS[kind]*3 and
          valid_hash(row["model_sha256"]), "wrong architecture, rate or seed")
    check(row["steps"] == 2500 and row["tokens"] == 40960000 and row["equal"]["steps"] == 640
          and row["sec"] > 0 and math.isclose(row["tok_s"]*row["sec"], row["tokens"]), "budget")
    history = row["history"]
    check([v[0] for v in history] == list(range(250, 2501, 250))
          and all(0 < a[2] < b[2] for a, b in zip(history, history[1:])), "history")
    for i, loss, sec, lr in history:
        factor = .55+.45*math.cos(math.pi*max(0., (i-2188)/312))
        check(math.isclose(lr, peak*factor) and 0 < sec <= row["sec"] and 0 < loss < 100, "schedule")
    for endpoint in (row, row["equal"]):
        check("test" not in endpoint and len(endpoint["holds"]) == 16, "evaluation")
        for v in endpoint["holds"]:
            check_quarters(v, N)
    check(len(row["extra"]) == len(env.get("extra_spans", [])), "extra evaluation")
    for v in row["extra"]:
        check_quarters(v, N)
    for name in ("calibration", "calibration_sec"):
        check((name in row) == (mode == "calibrated"), "unexpected calibration")
    if kind == "kinetic":
        check("local_bias" not in row and "final_bias" not in row, "unexpected gate")
        return
    initial, final = flat(row["local_bias"]), flat(row["final_bias"])
    check(len(set(final)) > 1 and all(math.isfinite(x) for x in final) and initial != final,
          "local biases did not train independently")
    if mode == "calibrated":
        cal = row["calibration"]
        check(row["calibration_sec"] > 0 and len(cal["starts"]) == 2 and all(-16 < x < 16 for x in initial)
              and all(0 < a < 1 and 0 < b < 1 and abs(a-b) <= .003
                      for a, b in zip(flat(cal["gain"]), flat(cal["target"]))), "failed calibration")
        for start in cal["starts"]:
            check(0 <= start < 117121417-8192 and all(start+8192 < a-BUFFER or start >= b+BUFFER
                  for a, b in env["spans"]+env.get("extra_spans", [])), "calibration overlaps hold")
    else:
        target = -1.52 if mode.startswith("shared") else 0.
        check(all(abs(x-target) < 1e-7 for x in initial), "initial bias mismatch")


def validate(data, seed):
    env, rows = data["env"], data["runs"]
    validate_env(env, seed)
    i = SEEDS.index(seed)
    expected = [ARMS[(i+j) % 6] for j in (0, 1, -1, 2, -2, 3)]
    check([r["mode"] for r in rows] == expected, "missing or reordered runs")
    for mode, r in zip(expected, rows):
        validate_row(r, env, mode)
    for key in ("shared_sha256", "gate_sha256", "common_sha256", "branch_rng", "rng"):
        check(len({r[key] for r in rows}) == 1 and valid_hash(rows[0][key]), "unpaired "+key)
    check(len({r["equal"]["rng"] for r in rows}) == 1 and valid_hash(rows[0]["equal"]["rng"]),
          "unpaired sampler")
    by = {r["mode"]: r for r in rows}
    h = {k: r["model_sha256"] for k, r in by.items()}
    check(h["zero"] == h["zero_low"] and h["shared"] == h["shared_low"] and len(set(h.values())) == 4,
          "post-installation weights mismatch")
    return by


def paired(xs, ys):
    out = contrast(xs, ys)
    ds = out["delta"]
    loo = [(sum(ds)-x)/(len(ds)-1) for x in ds]
    out["leave_one_out"] = [min(loo), max(loo)]
    return out


def summarize(records, originals):
    check(len(records) == 6 and len(originals) == 3 and
          len({tuple(d["env"][k] for k in ("torch", "cuda", "triton")) for d in records}) == 1,
          "missing seed or mixed environment")
    groups = [validate(d, s) for d, s in zip(records, SEEDS)]
    for key in ("common_sha256", "rng", "gate_sha256"):
        check(len({g["zero"][key] for g in groups}) == 6, "duplicated seed")
    refs = [prior(d, s) for d, s in zip(originals, SEEDS)]
    for g, old in zip(groups, refs):
        for k in ("shared_sha256", "gate_sha256", "branch_rng", "rng"):
            check(g["zero"][k] == old["gated"][k], "mismatch with prior extension")
        check(g["zero"]["equal"]["rng"] == old["gated"]["equal"]["rng"], "prior short sampler")
    methods = {}
    for m in ARMS:
        rows = [g[m] for g in groups]
        methods[m] = dict(short=budget([r["equal"] for r in rows]), long=budget(rows),
                          extra=budget([dict(holds=r["extra"]) for r in rows[3:]]),
                          tok_s=describe([r["tok_s"] for r in rows]))
    pairs = {}
    for a, b in PAIRS:
        out = dict(speed=describe([g[a]["tok_s"]/g[b]["tok_s"] for g in groups]))
        for key in ("short", "long", "extra"):
            out[key] = paired(methods[a][key]["nll"]["values"], methods[b][key]["nll"]["values"])
        out.update(repeated=describe(out["long"]["delta"][:3]), fresh=describe(out["long"]["delta"][3:]))
        pairs[a+"-"+b] = out
    interaction = {k: paired(pairs["shared_low-zero_low"][k]["delta"], pairs["shared-zero"][k]["delta"])
                   for k in ("short", "long", "extra")}
    repeats = {}
    for m, old in (("zero", "gated"), ("calibrated", "calibrated"), ("kinetic", "kinetic")):
        repeats[m] = {key: paired(methods[m][key]["nll"]["values"][:3],
                                  [nll(g[old] if key == "long" else g[old]["equal"]) for g in refs])
                      for key in ("short", "long")}
    repeat_bias_gap = [max(abs(x-y) for x, y in zip(flat(g["calibrated"]["local_bias"]),
                                                     flat(old["calibrated"]["local_bias"])))
                       for g, old in zip(groups, refs)]
    p = pairs["shared-calibrated"]
    decisions = dict(advance_shared=abs(p["long"]["mean"]) <= .01 and p["extra"]["mean"] <= .01,
                     low_rate_competitive=pairs["zero_low-calibrated"]["long"]["mean"] <= .01,
                     kinetic_lead=all(pairs["kinetic-"+m]["long"]["mean"] <= -.01 and
                                      pairs["kinetic-"+m]["long"]["wins"] >= 5 for m in ("shared","calibrated")))
    return dict(seeds=list(SEEDS), methods=methods, pairs=pairs, interaction=interaction, reruns=repeats,
                repeat_bias_gap=repeat_bias_gap,
                calibration_sec=describe([g["calibrated"]["calibration_sec"] for g in groups]),
                decisions=decisions)


def load(root=ROOT):
    return ([json.loads((root/f"bias{s}.json").read_text()) for s in SEEDS],
            [json.loads((ROOT.parent/"kpa_triad"/f"extended{s}.json").read_text()) for s in SEEDS[:3]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    print(json.dumps(summarize(*load(parser.parse_args().root)), indent=2, allow_nan=False))
