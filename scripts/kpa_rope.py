"""Fill the missing cells in the long WSD trial's position-encoding controls."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from lab.model import precompute_rope
from lab.tasks_v3 import PublicTokenDataset
from scripts.kpa_long import (BASE, BUDGETS, GATE, KPA, LR, SEEDS, WARMUP, calibrate,
                              split, train_run)
from scripts.kpa_tuned import FULL, full_rope, targets

PART, CAL, DOT = "GATE-PARTIAL", "CAL-PARTIAL", "BASE-PARTIAL"
METHODS = (PART, FULL, CAL, DOT)


def partial_rope(model):
    """Use binding-slice frequencies and the identity on all other channels."""
    for block in model.blocks:
        a = block.attn
        c, s = precompute_rope(a.head_dim//4, a.rope_cos.size(0))
        a.rope_cos.fill_(1.)
        a.rope_sin.zero_()
        a.rope_cos[:, :c.size(1)].copy_(c)
        a.rope_sin[:, :s.size(1)].copy_(s)


def main():
    import triton
    from scripts.kpa_budget import build, rotated, write
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--data", type=Path, default=Path("data_v3"))
    ap.add_argument("--rates", action="store_true",
                    help="repeat the original KPA and gate at validation-selected peak rates")
    args = ap.parse_args()
    seed = args.seed
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    files = {s: args.data/f"wt103_{s}.bin.zst" for s in ("train", "val")}
    train, val = (PublicTokenDataset(path, 512) for path in files.values())
    hold = split(train)
    env = dict(seed=seed, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               triton=triton.__version__, cuda=torch.version.cuda, train_n=train.n_tokens,
               hold_n=hold.n_tokens, hold_sha256=hashlib.sha256(hold.tokens.tobytes()).hexdigest(),
               sha256={s: hashlib.sha256(f.read_bytes()).hexdigest() for s, f in files.items()},
               lr=LR, warmup=WARMUP, budgets=list(BUDGETS))
    methods = METHODS
    if args.rates:
        methods = (KPA, GATE)
        del env["lr"]
        env["rates"] = {KPA: .0015, GATE: .0006}
    stem = f"rates{seed}" if args.rates else f"rope{seed}"
    path = args.out/(stem+".json")
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[])
    if env != state["env"]:
        raise ValueError("different environment")

    def save():
        write(args.out, stem, state)

    ids, target, shared = targets(train, seed)
    state["target"] = target.tolist()
    for m in rotated(methods, SEEDS.index(seed)):
        if any(r["idea"] == m and len(r.get("endpoints", [])) == 3 for r in state["runs"]):
            continue
        state["runs"] = [r for r in state["runs"] if r["idea"] != m]
        idea = {PART: GATE, CAL: GATE, DOT: BASE, FULL: KPA}.get(m, m)
        lr = env["rates"][m] if args.rates else LR
        model, opt, row = build(idea, "125m", 2048, seed, "short", lr)
        if shared != row["shared_sha256"]:
            raise ValueError("mismatched initialization")
        row["idea"] = m
        if m == FULL:
            full_rope(model)
        elif not args.rates:
            partial_rope(model)
        if m in (PART, CAL, GATE):
            row["gate"] = calibrate(model, ids, target if m == CAL else None)
            row["gate_sha256"] = hashlib.sha256(b"".join(
                b.attn.gate_proj.weight.detach().cpu().numpy().tobytes() for b in model.blocks)).hexdigest()
        state["runs"].append(row)
        print("start", seed, m, flush=True)
        train_run(model, opt, train, val, hold, row, save, peak_lr=lr)
        del model, opt


if __name__ == "__main__":
    main()
