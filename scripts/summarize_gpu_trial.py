"""Check the complete study and compute paired, descriptive comparisons."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev


def summarize(root):
    def read(stem):
        return json.loads((root / (stem + ".json")).read_text())

    env, screen, selected = read("env"), read("screen"), read("selected")
    if len(screen) != 12:
        raise ValueError("incomplete kernel screen")
    for row in screen:
        if "rejected" in row:
            continue
        if not (len(row["ms"]) == 7 and min(row["ms"]) > 0
                and row["median_ms"] == median(row["ms"])
                and len(row["ieee"]) == len(row["tf32"]) == 8):
            raise ValueError("incomplete timings or parity checks")
    choices = {"legacy": {"legacy"}, "fixed": {"fixed"}, "dynamic": {"packed", "reuse"}}
    for group, allowed in choices.items():
        best = min((r for r in screen if r["variant"] in allowed and "rejected" not in r),
                   key=lambda r: r["median_ms"])
        if selected[group] != best:
            raise ValueError("inconsistent selected configuration")
    speed = read("throughput")
    if sorted(r["group"] for r in speed) != sorted([*choices, "sdpa"]):
        raise ValueError("incomplete 125M benchmark")
    tok = {}
    for row in speed:
        if len(row["ms"]) != 5 or not math.isclose(16384000/median(row["ms"]), row["tok_s"]):
            raise ValueError("inconsistent throughput")
        tok[row["group"]] = row["tok_s"]
    result = dict(core_speedup={g: selected["legacy"]["median_ms"]/r["median_ms"]
                                for g, r in selected.items()},
                  full_speedup={g: x/tok["legacy"] for g, x in tok.items()},
                  sdpa_fraction={g: x/tok["sdpa"] for g, x in tok.items()})
    if (root / "launch.json").exists():
        launch = read("launch")
        candidates = [r for r in launch["candidates"] if "rejected" not in r]
        if len(launch["candidates"]) != 9 or any(
                len(r["ms"]) != 9 or r["median_ms"] != median(r["ms"])
                or len(r["tf32"]) != 8 for r in candidates):
            raise ValueError("incomplete launch tuning")
        winner = min((r for r in candidates if r["variant"] == "reuse"), key=lambda r: r["median_ms"])
        if launch["winner"] != winner or len(launch["ieee"]) != 8:
            raise ValueError("inconsistent winner")
        if [r["group"] for r in launch["e2e"]] != ["legacy", "tuned", "tuned", "legacy"]:
            raise ValueError("expected forward and reverse order")
        for r in launch["e2e"]:
            if len(r["ms"]) != 5 or not math.isclose(16384000/median(r["ms"]), r["tok_s"]):
                raise ValueError("inconsistent launch throughput")
        medians = {g: median(r["tok_s"] for r in launch["e2e"] if r["group"] == g)
                   for g in ("legacy", "tuned")}
        result["launch"] = dict(tiles=winner["tiles"], launch=winner["launch"],
            core_speedup=next(r["median_ms"] for r in candidates if r["variant"] == "legacy")
                         / winner["median_ms"],
            tok_s=medians, full_speedup=medians["tuned"]/medians["legacy"])
    if not env["steps"]:
        return result

    pilot = read("pilot")
    methods = ("BASELINE", "KPA-MATCHED", "KPA-PROOF-FIXED", "KPA-DOT-FIXED", "KPA-GATE")
    seeds = env["seeds"]
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seed")
    by_key = {(r["seed"], r["idea"]): r for r in pilot}
    if len(by_key) != len(pilot) or set(by_key) != {(s, m) for s in seeds for m in methods}:
        raise ValueError("incomplete experiment or duplicate result")
    for s in seeds:
        if len({by_key[s, m]["shared_sha256"] for m in methods}) != 1:
            raise ValueError("unmatched shared parameters")
    for r in pilot:
        if (r["steps"] != env["steps"] or r["tokens"] != 8192*r["steps"] or r["nan_steps"]
                or r["lr"] != .0018 or r["params"] <= 33_000_000):
            raise ValueError("inconsistent budget")
        for split in ("validation", "test"):
            if not math.isclose(math.log(r[split]["ppl"]), r[split]["loss"], abs_tol=.0001):
                raise ValueError("PPL/loss mismatch")
    def scores(m):
        return [by_key[s, m]["test"]["ppl"] for s in seeds]

    result["pilot"] = {}
    for m in methods:
        result["pilot"][m] = dict(test=mean(scores(m)), sd=stdev(scores(m)) if len(seeds)>1 else None,
                                  val=mean(by_key[s, m]["validation"]["ppl"] for s in seeds),
                                  sec=mean(by_key[s, m]["sec"] for s in seeds),
                                  tok_s=mean(by_key[s, m]["tok_s"] for s in seeds))
    result["paired_test_ppl"] = {}
    for m in ("KPA-MATCHED", "KPA-PROOF-FIXED"):
        for ref in methods:
            if m == ref:
                continue
            diffs = [v-u for v, u in zip(scores(m), scores(ref))]
            result["paired_test_ppl"][f"{m} - {ref}"] = dict(deltas=diffs, mean=mean(diffs))
    if (root / "confirm.json").exists():
        confirmation = read("confirm")
        if [r["seed"] for r in confirmation] != seeds or "launch" not in result:
            raise ValueError("incomplete confirmation")
        deltas = []
        for r in confirmation:
            base = by_key[r["seed"], "KPA-MATCHED"]
            if any(r[k] != base[k] for k in ("idea", "shared_sha256", "steps", "tokens", "lr",
                                             "params", "nan_steps")):
                raise ValueError("confirmation changed training conditions")
            deltas.append(r["test"]["ppl"]-base["test"]["ppl"])
        result["confirm"] = dict(test=mean(r["test"]["ppl"] for r in confirmation),
                                 sd=stdev(r["test"]["ppl"] for r in confirmation) if len(seeds)>1 else None,
                                 paired_delta=deltas, mean_delta=mean(deltas),
                                 sec=mean(r["sec"] for r in confirmation),
                                 tok_s=mean(r["tok_s"] for r in confirmation))
    if any("time_match" in r for r in pilot):
        result["matched_time"] = {}
        controls = ["BASELINE", "KPA-GATE"]
        if (root / "launch.json").exists() and "fixed_control" in launch:
            if [r["seed"] for r in launch["fixed_control"]] != seeds:
                raise ValueError("incomplete time-matched fixed control")
            for r in launch["fixed_control"]:
                by_key[r["seed"], "KPA-DOT-FIXED"]["time_match"] = r
            controls.append("KPA-DOT-FIXED")
        for m in controls:
            diffs, seconds, schedules = [], [], []
            for seed in seeds:
                base = by_key[seed, m]
                target = by_key[seed, "KPA-MATCHED"]
                run = base["time_match"]
                n = max(1, min(round(env["steps"]*target["sec"]/base["sec"]), 2*env["steps"]))
                if (run["steps"] != n or run["tokens"] != n*8192 or run["nan_steps"]
                        or any(run[k] != base[k] for k in ("seed", "idea", "lr", "shared_sha256"))):
                    raise ValueError("invalid time matching or initialization")
                schedules.append(n)
                seconds.append(run["sec"]/target["sec"])
                diffs.append(target["test"]["ppl"] - run["test"]["ppl"])
            trials = [by_key[s, m]["time_match"] for s in seeds]
            result["matched_time"][m] = dict(steps=schedules, time_ratios=seconds,
                sec=mean(r["sec"] for r in trials),
                sd=stdev(r["test"]["ppl"] for r in trials) if len(seeds)>1 else None,
                mean_ppl=result["pilot"]["KPA-MATCHED"]["test"]-mean(diffs),
                kpa_minus_control=diffs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2, allow_nan=False))
