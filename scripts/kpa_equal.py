"""Equal-update counterpart of the 1500 s trial, using its frozen rates and seeds."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.kpa_tuned import BASE, FINAL, GATE, KPA, data, evaluate, pilot, prepare, targets
from scripts.summarize_kpa_tuned import HOLD_HASH, grid, select, valid_env

STEPS = 9766
MODELS = (KPA, GATE, BASE)


def main():
    from scripts.kpa_budget import rotated, write
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, choices=FINAL)
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--grid", type=Path, default=Path("research/kpa_tuned"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--base-low", action="store_true", help="repeat SDPA at peak LR 0.0006")
    mode.add_argument("--common", action="store_true", help="sensitivity run at fixed peak LR 0.001")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed = args.seed
    stem = f"common{seed}" if args.common else f"equal{seed}"
    rates = select(grid(args.grid))["rates"]
    methods = MODELS
    if args.base_low:
        stem = f"soft{seed}"
        methods = (BASE,)
        rates = {BASE: .0006}
    elif args.common:
        methods = (KPA, GATE)
        rates = dict.fromkeys(methods, .001)
    path = args.out/f"{stem}.json"
    train, val, hold, env = data(args.data)
    valid_env(env)
    digest = hashlib.sha256(hold.tokens.tobytes()).hexdigest()
    if digest != HOLD_HASH:
        raise ValueError("different held-out tokens")
    env.update(seed=seed, rates=rates, steps=STEPS, hold_sha256=digest, kernel="short")
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[])
    if state["env"] != env:
        raise ValueError("different environment")
    cal = targets(train, seed)
    for idea in rotated(methods, FINAL.index(seed)):
        if any(r["idea"] == idea for r in state["runs"]):
            continue
        print("start", seed, idea, rates[idea], flush=True)
        model, opt, row = prepare(train, idea, seed, rates[idea], cal)
        row.update(pilot(model, opt, train, rates[idea], STEPS))
        row["rng_end"] = hashlib.sha256(json.dumps(train.rng.bit_generator.state,
                                                  sort_keys=True).encode()).hexdigest()
        row["val"] = evaluate(model, val)
        row["hold"] = evaluate(model, hold)
        state["runs"].append(row)
        write(args.out, stem, state)
        print("done", seed, idea, row["hold"]["ppl"], flush=True)
        del model, opt


if __name__ == "__main__":
    main()
