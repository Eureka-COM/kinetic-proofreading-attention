"""Check the complete local-gain trial and aggregate paired metrics on CPU."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from scripts.summarize_kpa_budget import SEEDS, check, contrast, describe

BASE, KPA = "BASELINE", "KPA-MATCHED"
LOCAL = ("KPA-SELF", "KPA-NORM")
SPEED = (BASE, KPA, *LOCAL, "KPA-MEAN")
SMALL = (*SPEED, "KPA-DOT-FIXED", "KPA-DOT-MASS")


def groups(rows, methods, seconds):
    result = []
    check(len(rows) == len(methods)*len(SEEDS), "incomplete runs")
    for seed in SEEDS:
        group = {r["idea"]: r for r in rows if r["seed"] == seed}
        check(set(group) == set(methods), "missing or duplicate methods")
        check(len({r["shared_sha256"] for r in group.values()}) == 1, "unpaired weights")
        for r in group.values():
            if seconds is None:
                check(r["steps"] == 500 and r["tokens"] == 4096000 and r["lr"] == .0018
                      and r["nan_steps"] == 0 and r["sec"] > 0, "invalid small budget")
            else:
                check(r["budget"] == seconds and seconds <= r["sec"] < seconds + 2 and r["lr"] == .001
                      and r["tokens"] == r["steps"]*16384 and r["history"][-1][0] == r["steps"]
                      and math.isclose(r["tok_s"]*r["sec"], r["tokens"]), "invalid timed budget")
            for split in ("val", "test"):
                n = 283136 if split == "test" else 247040 if seconds is None else 246784
                check(r[split]["tokens"] == n and abs(math.log(r[split]["ppl"]) - r[split]["loss"]) < .0001,
                      "incorrect evaluation")
        result.append(group)
    return result


def fusion_stats(rows):
    check([(r["length"], r["idea"]) for r in rows] ==
          [(length, m) for length in (512, 2048) for m in LOCAL], "missing fusion timings")
    out = {}
    for r in rows:
        speed = r["tok_s"]
        for k in ("fused", "eager"):
            times = r["ms"][k]
            check(len(times) == 6 and min(times) > 0 and math.isclose(speed[k], 16384000/median(times)),
                  "invalid fusion throughput")
        out.setdefault(str(r["length"]), {})[r["idea"]] = dict(
            **speed, ratio=speed["fused"]/speed["eager"])
    return out


def summarize(data, fusion=None, gate=None):
    required = {m+"_torch."+p for m in ("norm", "self") for p in ("bfloat16", "float32")}
    check(set(data["parity"]) == required, "missing numerical checks")
    for errors in data["parity"].values():
        check(set(errors) == {"out", "dx", "qkv.weight", "proj.weight", "g0", "g1"}
              and all(math.isfinite(v) and v >= 0 for v in errors.values()), "incomplete error measurements")
    speed = {}
    check(len(data["speed"]) == 20, "incomplete speed checks")
    for length in (512, 2048):
        rows = [r for r in data["speed"] if r["length"] == length]
        expected = [(s, i) for s, seq in (("forward", SPEED), ("reverse", SPEED[::-1])) for i in seq]
        check([(r["direction"], r["idea"]) for r in rows] == expected, "incorrect measurement order")
        for r in rows:
            check(len(r["ms"]) == 5 and min(r["ms"]) > 0 and
                  math.isclose(16384000/median(r["ms"]), r["tok_s"]), "invalid throughput")
        rates = {m: mean(r["tok_s"] for r in rows if r["idea"] == m) for m in SPEED}
        speed[str(length)] = {m: dict(tok_s=v, vs_kpa=v/rates[KPA], vs_sdpa=v/rates[BASE],
                                     peak_mb=max(r["peak_mb"] for r in rows if r["idea"] == m))
                              for m, v in rates.items()}
    small = groups(data["small"], SMALL, None)
    winner = min(LOCAL, key=lambda m: mean(g[m]["val"]["loss"] for g in small))
    check(data["winner"] == winner, "incorrect validation selection")
    final = groups(data["final"], (BASE, KPA, winner), data["env"]["seconds"])
    probe = []
    for g in small:
        layers = g[KPA]["probe"]
        check(len(layers) == 8, "missing probe layers")
        probe.extend(layers)
    rmse = {}
    for key in ("self", "norm", "mean", "oracle_position"):
        values = [r["mse"][key] for r in probe]
        check(all(math.isfinite(v) and v >= 0 for v in values), "invalid gain errors")
        rmse[key] = math.sqrt(mean(values))
    report = dict(seeds=list(SEEDS), speed=speed, winner=winner, gain_rmse=rmse,
                  gain_rms=math.sqrt(mean(p["rms"]**2 for p in probe)),
                  small=describe(small), final=describe(final))
    for stage in ("small", "final"):
        rows = report[stage]
        report[stage+"_winner_minus"] = {
            key: contrast(rows[winner]["test"], r["test"]) for key, r in rows.items() if key != winner}
    if fusion is not None:
        report["fusion"] = fusion_stats(fusion)
    if gate is not None:
        name = "ABL-104-GATE"
        controls = groups(gate, (name,), data["env"]["seconds"])
        check(all(g[name]["shared_sha256"] == trial[BASE]["shared_sha256"]
                  for g, trial in zip(controls, final)), "unpaired gate")
        report["additional_gate"] = describe(controls)[name]
        report["winner_minus_gate"] = contrast(report["final"][winner]["test"],
                                               report["additional_gate"]["test"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    def optional(name):
        path = args.path.with_name(name + ".json")
        return json.loads(path.read_text()) if path.is_file() else None
    result = summarize(json.loads(args.path.read_text()), optional("fusion"), optional("gate"))
    print(json.dumps(result, indent=2, allow_nan=False))
