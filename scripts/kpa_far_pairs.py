"""Post-hoc CPU positive control: one record per position, always answerable."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from lab.model import ModelConfig, build_model_and_optimizer
from scripts.kpa_far import MASS, METHODS, PROOF, SEEDS, intervene, modes

CONFIRM = (307, 503, 701, 907, 1213, 1601, 2203, 2801)


def sample(n, t, rng):
    if t < 16:
        raise ValueError(t)
    def ranks(d):
        return torch.rand(n, d, generator=rng).argsort(1)
    keys, values = ranks(32)[:, :8], ranks(16)[:, :8]
    i = torch.arange(n)
    j = torch.randint(8, (n,), generator=rng)
    k = (j+torch.randint(1, 8, (n,), generator=rng)) % 8
    x = torch.randint(48, 64, (n, t), generator=rng)
    x[:, :8], x[:, -1] = keys, keys[i, j]
    swap = values.clone()
    swap[i, j], swap[i, k] = values[i, k], values[i, j]
    return x, values+32, swap+32, values[i, j], values[i, k]


def logits(model, x, values):
    # Each record consists of the sum of its key and value embeddings.
    z = model.tok_emb(x)
    first = (z[:, :8]+model.tok_emb(values)) * (2**-.5)
    z = model.blocks[0](torch.cat([first, z[:, 8:]], 1))
    return F.linear(model.norm_f(z[:, -1]), model.lm_head.weight[32:48])


@torch.no_grad()
def evaluate(model, t, seed):
    rng = torch.Generator().manual_seed(910000+seed+t)
    totals = torch.zeros(4, dtype=torch.long)
    for _ in range(32):
        x, v, u, y, target = sample(32, t, rng)
        a, b = logits(model, x, v).argmax(-1), logits(model, x, u).argmax(-1)
        for i, hits in enumerate((a == y, b == target, (a == y) & (b == target), a != b)):
            totals[i] += hits.sum()
    return dict(zip(("correct", "swap_correct", "both", "changed"), totals.tolist()), n=1024)


def run(idea, seed, steps):
    cfg = ModelConfig(vocab_size=64, d_model=64, n_layers=1, n_heads=1,
                      d_ff=128, max_seq_len=72, idea_id=idea)
    torch.manual_seed(seed)
    model, opt = build_model_and_optimizer(cfg, .003)
    model.blocks[0].attn.span = 8
    sha = hashlib.sha256()
    for k, p in model.named_parameters():
        if not k.endswith((".g0", ".g1")):
            sha.update(p.detach().numpy().tobytes())
    rng = torch.Generator().manual_seed(seed+5000)
    for _ in range(steps):
        x, v, _, y, _ = sample(32, 24, rng)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits(model, x, v), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    out = dict(idea=idea, seed=seed, shared_sha256=sha.hexdigest(), eval={})
    for mode in modes(idea):
        intervene(model, mode)
        out["eval"][mode] = {str(t): evaluate(model, t, seed) for t in (24, 72)}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--confirm", action="store_true", help="Eight new seeds comparing the two kinetic reads")
    args = p.parse_args()
    torch.set_num_threads(1)
    state = dict(torch=str(torch.__version__), steps=800, runs=[])
    seeds, methods = (CONFIRM, (PROOF, MASS)) if args.confirm else (SEEDS, METHODS)
    for seed in seeds:
        for idea in methods:
            start = perf_counter()
            row = run(idea, seed, state["steps"])
            print(seed, idea, row["eval"]["native"], round(perf_counter()-start, 2), flush=True)
            state["runs"].append(row)
            temp = args.output.with_suffix(".tmp")
            temp.write_text(json.dumps(state, indent=2, allow_nan=False)+"\n")
            temp.replace(args.output)
