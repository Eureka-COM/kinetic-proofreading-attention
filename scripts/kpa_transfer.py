"""Exploratory numerical sensitivity test on the validation grid. No test or hold scores."""
import argparse
import json
from pathlib import Path

from scripts.kpa_packed import variants
from scripts.kpa_tuned import (KPA, PILOT, RATES, STEPS, data, evaluate, pilot, prepare, targets)
from scripts.kpa_wall import configure


def jobs():
    # Cover all grid cells regardless of the winning learning rate.
    for i, seed in enumerate(PILOT):
        for lr in RATES[::1 if i == 0 else -1]:
            yield seed, lr, "combined"
        yield seed, .001, "packed"


def main():
    from scripts.kpa_budget import write
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_v3"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, val, _, env = data(args.data)
    env.update(steps=STEPS, seeds=list(PILOT), rates=list(RATES))
    path = args.out/"transfer.json"
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[])
    if state["env"] != env:
        raise ValueError("changed numerical experiment")
    seed = None
    for new_seed, lr, kernel in jobs():
        if any((r["seed"], r["lr"], r["tag"]) == (new_seed, lr, kernel) for r in state["runs"]):
            continue
        if seed != new_seed:
            seed = new_seed
            cal = targets(train, seed)
        print("start", seed, lr, kernel, flush=True)
        model, opt, row = prepare(train, KPA, seed, lr, cal)
        row.update(tag=kernel, kernel=variants()[kernel])
        configure(model, True, row["kernel"])
        row.update(pilot(model, opt, train, lr))
        row["val"] = evaluate(model, val)
        state["runs"].append(row)
        write(args.out, path.stem, state)
        print("val", seed, lr, kernel, row["val"]["ppl"], flush=True)
        del model, opt


if __name__ == "__main__":
    main()
