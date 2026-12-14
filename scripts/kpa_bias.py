"""Paired initial-bias / peak-LR experiment with direct local Softmax controls."""
import argparse
import copy
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from lab.kpa_triad import Adjacent, install, LAYERS
from scripts.kpa_balanced import BUFFER, N, SPANS, Segments, split, validate_data
from scripts.kpa_triad import cooled, decay, fingerprint
from scripts.kpa_triad_long import COOL, STEPS, gains
from scripts.summarize_kpa_triad import BRANCH, LENGTH, LR, WARM

SEEDS = (1987, 4271, 8179, 3059, 6217, 10513)
MODES = ("kinetic", "calibrated", "zero", "shared", "zero_low", "shared_low")
BIAS = -1.52


def order(seed):
    i = SEEDS.index(seed)
    return [MODES[(i+j) % 6] for j in (0, 1, 5, 2, 4, 3)]


def lower_order(seed):
    from itertools import permutations
    return list(permutations(("kinetic", "calibrated", "zero_low")))[SEEDS.index(seed)]


def additional_split(source, old):
    starts = [(4*i+1)*source.n_tokens//64-N//2 for i in range(SPANS)]
    spans = [(s, s+N+1) for s in starts]
    sections, a = [], 0
    for left, right in sorted([*map(tuple, old), *spans]):
        if left-BUFFER-a <= LENGTH:
            raise ValueError("overlap")
        sections.append((a, left-BUFFER))
        a = right+BUFFER
    sections.append((a, source.n_tokens))
    extra, digest = [], hashlib.sha256()
    for left, right in spans:
        d = copy.copy(source)
        d.tokens, d.n_tokens = source.tokens[left:right], right-left
        digest.update(d.tokens.tobytes())
        extra.append(d)
    return Segments(source, sections), extra, dict(extra_spans=spans, extra_sha256=digest.hexdigest())


def initialize(model, mode):
    """Only local biases are initialized. All stay independently trainable."""
    local = [b.attn for b in model.blocks if isinstance(b.attn, Adjacent)]
    for a in local:
        a.direct_softmax = mode != "kinetic"
        if a.direct_softmax:
            torch.nn.init.constant_(a.gate_proj.bias, BIAS if mode.startswith("shared") else 0.)
    return local


def make(seed, mode, lr):
    from scripts.kpa_budget import GATE, build
    model, _, info = build(GATE, "125m", 2048, seed, "short", lr)
    gate = hashlib.sha256()
    for block in model.blocks:
        gate.update(block.attn.gate_proj.weight.detach().cpu().numpy().tobytes())
    kind = "kinetic" if mode == "kinetic" else "gated"
    install(model, kind, LENGTH)
    model.train()
    info.pop("idea")
    info.update(gate_sha256=gate.hexdigest(), mode=mode, layers=list(LAYERS[kind])*3,
                params=sum(p.numel() for p in model.parameters()))
    return model, initialize(model, mode), info


def calibrate(model, train, seed):
    from scripts.kpa_budget import DEVICE
    rng = np.random.default_rng(20_000_000+seed)
    positions = train.locate(rng.integers(train.ends[-1], size=2))
    ids = torch.tensor(np.stack([train.tokens[i:i+LENGTH] for i in positions]).astype(np.int64), device=DEVICE)
    ref, _, _ = make(seed, "kinetic", LR)
    target = gains(ref, ids)
    del ref
    actual = gains(model, ids, target)
    torch.testing.assert_close(actual, target, rtol=0, atol=.003)
    return dict(starts=positions.tolist(), target=target.tolist(), gain=actual.tolist())


def hashes(model):
    """Hash trainable weights after the local replacement and bias adjustment."""
    full, common = hashlib.sha256(), hashlib.sha256()
    for name, p in model.named_parameters():
        data = p.detach().cpu().numpy().tobytes()
        for digest in (full, common) if ".gate_proj." not in name and not name.endswith((".g0", ".g1")) else (full,):
            digest.update(name.encode()+b"\0")
            digest.update(data)
    return dict(model_sha256=full.hexdigest(), common_sha256=common.hexdigest())


def setup(train, seed, mode, lr, record):
    model, local, row = make(seed, mode, lr)
    if mode == "calibrated":
        torch.cuda.synchronize()
        start = perf_counter()
        row["calibration"] = calibrate(model, train, seed)
        torch.cuda.synchronize()
        row["calibration_sec"] = perf_counter()-start
    if record:
        row.update(hashes(model))
        if mode != "kinetic":
            row["local_bias"] = [a.gate_proj.bias.detach().tolist() for a in local]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01, betas=(.9, .95))
    train.rng = np.random.default_rng(seed*100+1)
    return model, opt, row


def trial(train, holds, extra, seed, mode, *, lower=False):
    from run_bench_v3 import set_lr
    from scripts.kpa_budget import DEVICE, timed, update
    from scripts.kpa_context import long_eval
    lr = .0006 if lower or mode.endswith("_low") else LR

    def step():
        return update(model, opt, lambda: train.sample_batch(2, DEVICE), 1)

    model, opt, _ = setup(train, seed, mode, lr, False)
    timed(step, 5)
    del model, opt
    model, opt, row = setup(train, seed, mode, lr, True)
    row["history"] = []
    torch.cuda.synchronize()
    start, paid = perf_counter(), 0.
    for i in range(1, STEPS+1):
        set_lr(opt, lr*min(1., i/WARM)*decay((i-STEPS+COOL)/COOL))
        loss = step()
        if i % 250 == 0:
            row["history"].append([i, loss.item(), paid+perf_counter()-start, opt.param_groups[0]["lr"]])
            print(mode, row["history"][-1], flush=True)
        if i == BRANCH:
            torch.cuda.synchronize()
            paid = perf_counter()-start
            row["branch_rng"] = fingerprint(train)
            row["equal"] = cooled(model, opt, train, holds, peak_lr=lr)
            if fingerprint(train) != row["branch_rng"]:
                raise ValueError("branch contaminated the main sampler")
            torch.cuda.synchronize()
            start = perf_counter()
        if i == 640 and fingerprint(train) != row["equal"]["rng"]:
            raise ValueError("training starts differ")
    torch.cuda.synchronize()
    sec = paid+perf_counter()-start
    row.update(steps=i, sec=sec, tokens=i*16384, tok_s=i*16384/sec, rng=fingerprint(train),
               holds=[long_eval(model, ds) for ds in holds], extra=[long_eval(model, ds) for ds in extra])
    if mode != "kinetic":
        row["final_bias"] = [b.attn.gate_proj.bias.detach().tolist() for b in model.blocks
                             if isinstance(b.attn, Adjacent)]
    return row


def main():
    import fla
    from scripts.kpa_budget import write
    from scripts.kpa_tuned import data
    from tests.test_flash_adjacent import check_softmax
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--lower", action="store_true", help="replicate three arms at 0.0006")
    args = p.parse_args()
    seed = args.seed
    stem = ("low" if args.lower else "bias")+str(seed)
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out/f"{stem}.json").exists():
        raise FileExistsError(stem)
    source, _, _, env = data(args.data)
    _, _, meta = split(source)
    env.update(meta)
    validate_data(env)
    source.seq_len = LENGTH
    train, holds, long_meta = split(source)
    if long_meta["hold_sha256"] != meta["hold_sha256"] or long_meta["spans"] != meta["spans"]:
        raise ValueError("different hold")
    extra = []
    if seed in SEEDS[3:]:
        train, extra, fields = additional_split(source, meta["spans"])
        env.update(fields)
    probe = check_softmax("cuda", LENGTH, torch.bfloat16)
    if not all(0 <= e < .02 for e in probe):
        raise ValueError(probe)
    print("checks", max(probe), flush=True)
    env.update(seed=seed, length=LENGTH, fla=fla.__version__, long_starts=int(train.ends[-1]),
               active_train_n=train.n_tokens, probe=probe,
               source_sha256=hashlib.sha256(Path("env.sha256").read_bytes()).hexdigest()
               if Path("env.sha256").exists() else None)
    state = dict(env=env, runs=[])
    for mode in (lower_order(seed) if args.lower else order(seed)):
        row = trial(train, holds, extra, seed, mode, lower=args.lower)
        state["runs"].append(row)
        write(args.out, stem, state)
        print("done", seed, mode, row["tok_s"], flush=True)


if __name__ == "__main__":
    main()
