"""Matched-token screening of two source checkpoints and one query checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from lab.kpa_transport import TransportAttention, pack, read
from scripts.kpa_balanced import split, validate_data
from scripts.kpa_tuned import data, evaluate, prepare, targets
from scripts.kpa_wall import configure
from scripts.summarize_kpa_joint_precision import summarize as select
from scripts.summarize_kpa_transport import BASE, GATE, KPA, LR, STEPS, SEEDS, order


def probe():
    from lab.flash_transport import transform, finish
    torch.manual_seed(234)
    xs = [torch.randn(s, device="cuda", dtype=torch.bfloat16, requires_grad=True)
          for s in [(2, 3, 512, 64)]*3+[(2, 512, 3)]]
    q, k, v, g = xs
    z = F.scaled_dot_product_attention(q, k, transform(v), is_causal=True)
    y = finish(z, g, "transport")
    delta = torch.randn_like(y)
    grads = torch.autograd.grad(y, xs, delta)
    q, k, v, g = [x.detach().float().requires_grad_() for x in xs]
    ref = read(F.scaled_dot_product_attention(q, k, pack(v), is_causal=True), g)
    rg = torch.autograd.grad(ref, (q, k, v, g), delta.float())
    errors = [((a.float()-b).norm()/b.norm()).item() for a, b in zip((y, *grads), (ref, *rg))]
    if not all(0 <= e < .02 for e in errors):
        raise ValueError(errors)
    return dict(backend=type(z.grad_fn).__name__, relative_l2=errors)


def trial(train, seed, cal, mode, kernel, *, steps=STEPS):
    from run_bench_v3 import set_lr
    from scripts.kpa_budget import DEVICE, schedule, timed, update
    idea = dict(base=BASE, kpa=KPA).get(mode, GATE)

    def build():
        model, opt, row = prepare(train, idea, seed, LR, cal)
        if mode == "kpa":
            configure(model, True, kernel)
        else:
            for idx, b in enumerate(model.blocks):
                if train.seq_len > b.attn.rope_cos.size(0):
                    from lab.model import precompute_rope
                    c, s = precompute_rope(b.attn.head_dim, train.seq_len)
                    b.attn.rope_cos, b.attn.rope_sin = c.to(DEVICE), s.to(DEVICE)
                layer = ("gate" if idx % 4 == 3 else "linear") if mode == "hybrid" else mode
                b.attn = TransportAttention(b.attn, layer, fused=True)
        model.train()
        return model, opt, row

    def step():
        return update(model, opt, lambda: train.sample_batch(16384//train.seq_len, DEVICE), 1)

    model, opt, _ = build()
    timed(step, 4)
    del model, opt
    model, opt, row = build()
    torch.cuda.synchronize()
    start = perf_counter()
    history = []
    for i in range(1, steps+1):
        set_lr(opt, LR*schedule(i/steps))
        loss = step()
        if i % 128 == 0:
            history.append([i, loss.item(), perf_counter()-start])
            print(mode, history[-1], flush=True)
    torch.cuda.synchronize()
    sec = perf_counter()-start
    state = hashlib.sha256(json.dumps(train.rng.bit_generator.state, sort_keys=True).encode()).hexdigest()
    row.update(mode=mode, steps=steps, tokens=steps*16384, sec=sec, tok_s=steps*16384/sec,
               history=history, rng=state)
    return model, row


def main():
    from scripts.kpa_budget import write
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_v3"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--screen", type=Path, default=Path("research/kpa_joint_precision/precision.json"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    seed = args.seed
    stem = f"transport{seed}"
    if (args.out/f"{stem}.json").exists():
        raise FileExistsError(stem)
    source, val, _, env = data(args.data)
    train, holds, meta = split(source)
    env.update(meta)
    validate_data(env)
    kernel = select(json.loads(args.screen.read_text()))["kernel"]
    env.update(seed=seed, kernel=kernel, microbatch=32, probe=probe())
    print(env["probe"], flush=True)
    cal = targets(train, seed)
    state = dict(env=env, runs=[])
    for mode in order(seed):
        model, row = trial(train, seed, cal, mode, kernel)
        row["val"] = evaluate(model, val)
        row["holds"] = [evaluate(model, ds) for ds in holds]
        state["runs"].append(row)
        write(args.out, stem, state)
        print("done", seed, mode, row["tok_s"], flush=True)
        del model


if __name__ == "__main__":
    main()
