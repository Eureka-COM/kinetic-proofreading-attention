"""Validate the follow-up grid, recompute paired effects and the 125M speed target."""
import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev


def read(path):
    return json.loads(path.read_text())


def crossing(path):
    runs = read(path)["runs"]
    kpa = runs["kpa_flash_2500"]
    target = kpa["curve"][-1]["val_loss"]
    rows = {}
    for name in ("baseline_wallclock", "gate_wallclock"):
        r = runs[name]
        curve = r["curve"]
        i = next(i for i, point in enumerate(curve) if point["val_loss"] <= target)
        if i == 0:
            raise ValueError("unbracketed crossing")
        a, b = curve[i-1], curve[i]
        fraction = (a["val_loss"]-target) / (a["val_loss"]-b["val_loss"])
        step = a["step"] + fraction * (b["step"]-a["step"])
        times = [r["train_sec"] * n / r["steps_lm"] for n in (a["step"], step, b["step"])]
        rows[name] = dict(step_bracket=[a["step"], b["step"]], interpolated_step=step,
                          estimated_seconds=times, kpa_speedup=kpa["train_sec"]/times[1],
                          target_tok_s=kpa["tokens_lm"]/times[1])
    return dict(target_val_loss=target, curves=rows)


def summarize(root):
    expected = None
    test, long, results = {}, {}, {}
    for name in ("mass", "route", "recent"):
        path = root / name
        cfg = read(path / "protocol.json")
        modes = cfg.pop("modes")
        if expected is None:
            expected = cfg
        if expected != cfg:
            raise ValueError("unmatched protocol, inputs or batch streams")
        seeds, lrs = cfg["seeds"], cfg["lrs"]
        selection = read(path / "selection.json")
        runs = read(path / "runs.json")
        scores = read(path / "scores.json")
        if sorted((r["mode"], r["seed"], r["lr"]) for r in runs) != sorted(product(modes, seeds, lrs)):
            raise ValueError("incomplete grid or duplicate run")
        if sorted((r["mode"], r["seed"]) for r in scores) != sorted(product(modes, seeds)):
            raise ValueError("incomplete test or duplicate score")
        for m in modes:
            vals = {lr: mean(r["val_bpb"] for r in runs if r["mode"] == m and r["lr"] == lr)
                    for lr in lrs}
            lr = min(vals, key=vals.get)
            by_seed = {r["seed"]: r for r in scores if r["mode"] == m}
            if m in results or selection[m] != lr or any(r["lr"] != lr for r in by_seed.values()):
                raise ValueError("duplicate method or inconsistent validation selection")
            test[m] = [by_seed[s]["test_bpb"] for s in seeds]
            long[m] = [by_seed[s]["long_bpb"] for s in seeds]
            results[m] = dict(val=vals, lr=lr, test=mean(test[m]), sd=stdev(test[m]),
                              long=mean(long[m]), degradation=mean(long[m])-mean(test[m]))

    contrasts = {}
    for a, b in (("dot", "full"), ("proof", "dot"), ("proof_fixed", "dot_fixed"),
                 ("kpa", "dot_mass"), ("kpa", "proof"), ("kpa", "proof_fixed"),
                 ("kpa", "full"), ("proof_fixed", "full"), ("dot_recent16", "kpa"), ("dot_recent16", "dot_mass"),
                 ("dot_recent16", "gate"), ("dot_fixed", "full"), ("dot_fixed", "gate")):
        delta = [x-y for x, y in zip(test[a], test[b])]
        contrasts[f"{a} - {b}"] = dict(deltas=delta, mean=mean(delta), sd=stdev(delta))
    probes = {}
    for name in ("interventions", "replication"):
        rows = read(root / (name + ".json"))
        if [r["seed"] for r in rows] != seeds or any(r["lr"] != results["kpa"]["lr"] for r in rows):
            raise ValueError("wrong checkpoints")
        probes[name] = {m: mean(r["bpb"][m] - r["bpb"]["original"] for r in rows)
                        for m in rows[0]["bpb"]}
    windows = read(root / "window.json")["runs"]
    sliding = {}
    for m in ("full", "proof_fixed", "kpa"):
        rows = [r for r in windows if r["mode"] == m]
        if [r["seed"] for r in rows] != seeds or any(r["lr"] != results[m]["lr"] for r in rows):
            raise ValueError("wrong window checkpoints")
        sliding[m] = {k: mean(r[k] for r in rows) for k in ("reset64", "reset256", "sliding64_in_256")}
    return dict(methods=results, paired=contrasts, frozen_delta=probes, sliding=sliding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = summarize(args.root)
    report["speed_target"] = crossing(Path("results_v3/flash_kpa_wallclock_longctx.json"))
    print(json.dumps(report, indent=2, allow_nan=False))
