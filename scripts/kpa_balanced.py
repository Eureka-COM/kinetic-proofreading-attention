"""Counterbalanced equal-time test on distributed held-out spans of WikiText-103."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from lab.tasks_v3 import PublicTokenDataset
from scripts.kpa_tuned import data, evaluate, prepare, targets
from scripts.kpa_wall import configure
from scripts.summarize_kpa_balanced import (BASE, GATE, KPA, RATES, SEEDS, SPANS, N, BUFFER,
                                            SECONDS, order, validate_data)
from scripts.summarize_kpa_joint_precision import summarize


def intervals(size, n=SPANS, predictions=N, guard=BUFFER):
    """Pairs of half-open train and hold intervals. Last training interval follows last hold."""
    if n <= 0 or guard < 0 or predictions <= 0 or size//n <= predictions+2*guard+1028:
        raise ValueError("insufficient room for guarded evaluation spans")
    train, holds, begin = [], [], 0
    for j in range(n):
        start = (2*j+1)*size//(2*n) - predictions//2
        stop = start+predictions+1
        train.append((begin, start-guard))
        holds.append((start, stop))
        begin = stop+guard
    train.append((begin, size))
    return train, holds


class Segments(PublicTokenDataset):
    """Draw uniformly among valid starts without joining unrelated text."""
    def __init__(self, source, sections):
        self.tokens, self.seq_len = source.tokens, source.seq_len
        self.n_tokens = sum(b-a for a, b in sections)
        counts = np.array([b-a-self.seq_len for a, b in sections])
        if not len(counts) or np.any(counts <= 0):
            raise ValueError("empty interval")
        self.ends = counts.cumsum()
        self.offsets = np.array([a for a, b in sections]) - (self.ends-counts)
        self.rng = np.random.default_rng(0)

    def locate(self, indices):
        return indices+self.offsets[np.searchsorted(self.ends, indices, side="right")]

    def sample_batch(self, batch_size, device):
        ids = self.locate(self.rng.integers(self.ends[-1], size=batch_size))
        a = np.stack([self.tokens[i:i+self.seq_len+1] for i in ids]).astype(np.int64)
        t = torch.from_numpy(a).to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]

    def iter_eval_batches(self, *args, **kwargs):
        raise RuntimeError("segmented source is only for training")


def split(source):
    sections, spans = intervals(source.n_tokens)
    hold = []
    digest = hashlib.sha256()
    for a, b in spans:
        ds = copy.copy(source)
        ds.tokens, ds.n_tokens = source.tokens[a:b], b-a
        digest.update(ds.tokens.tobytes())
        hold.append(ds)
    train = Segments(source, sections)
    return train, hold, dict(train_n=train.n_tokens, valid_starts=int(train.ends[-1]),
                             hold_sha256=digest.hexdigest(), spans=[list(p) for p in spans])


def main():
    from scripts.kpa_budget import DEVICE, timed, train_seconds, update, write
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_v3"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--batch32", action="store_true", help="paired KPA and SDPA without accumulation")
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--screen", type=Path, default=Path("research/kpa_joint_precision/precision.json"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    seed = args.seed
    source, val, _, env = data(args.data)
    train, holds, meta = split(source)
    env.update(meta)
    validate_data(env)
    kernel = summarize(json.loads(args.screen.read_text()))["kernel"]
    env.update(seed=seed, kernel=kernel, seconds=SECONDS)
    batch = 32 if args.batch32 else 8
    if args.batch32:
        env.update(microbatch=32)
    stem = f"batch{seed}" if args.batch32 else f"balanced{seed}"
    path = args.out/f"{stem}.json"
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[])
    if state["env"] != env:
        raise ValueError("changed environment")
    cal = targets(train, seed)
    for tag in order(seed, args.batch32):
        if any(r["tag"] == tag for r in state["runs"]):
            continue
        idea = tag if tag in (BASE, GATE) else KPA
        lr = RATES[tag]
        print("start", seed, tag, lr, flush=True)
        model, opt, _ = prepare(train, idea, seed, .0001, cal)
        configure(model, idea == KPA, kernel)
        timed(lambda: update(model, opt, lambda: train.sample_batch(batch, DEVICE), 32//batch), 4)
        del model, opt
        model, opt, row = prepare(train, idea, seed, lr, cal)
        configure(model, idea == KPA, kernel)
        row.update(tag=tag, kernel=kernel if idea == KPA else None)
        row.update(train_seconds(model, opt, train, lr, SECONDS, microbatch=batch))
        row["val"] = evaluate(model, val)
        row["holds"] = [evaluate(model, ds) for ds in holds]
        state["runs"].append(row)
        write(args.out, stem, state)
        print("done", seed, tag, row["steps"], flush=True)
        del model, opt


if __name__ == "__main__":
    main()
