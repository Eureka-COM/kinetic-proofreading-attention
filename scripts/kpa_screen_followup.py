"""Exploratory sharpening and a multi-attribute test with frozen controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.kpa_contrast import unit
from scripts.kpa_screen import (MASKS, N, SPLITS, TEMPS, classify, configs, features,
                                load, reference, similarities, terms)

SEEDS = tuple(range(52001, 52013))
FAMILIES = ("dot", "kpa", "screen_dot", "screen_kpa", "power", "screen_power", "screen_min")


def synthetic(seed, ordinary=False):
    rng = np.random.default_rng(seed)
    q = unit(rng.normal(size=(N//2, 4, 16)))
    cos = np.full((N//2, 2, 4), .55)
    cos[:, :, 0] = .8
    perm = rng.random((N//2, 3)).argsort(-1)
    cos[:, 1, 1:] = .4 if ordinary else np.array([.95, .15, .55])[perm]
    z = rng.normal(size=(N//2, 2, 4, 16))
    orth = unit(z-(z*q[:, None]).sum(-1, keepdims=True)*q[:, None])
    k = cos[..., None]*q[:, None] + np.sqrt(1-cos[..., None]**2)*orth
    labels = rng.integers(10, size=N//2)
    others = (labels + rng.integers(1, 10, size=N//2)) % 10
    order = rng.permutation(N)
    v = np.eye(10)[np.stack([labels, others], axis=1).ravel()[order]]
    return 4*q, (4*k.reshape(N, 4, 16)[order], v), labels


def grid():
    yield from configs()
    for t in TEMPS:
        yield "power", -2., t
        for c in MASKS:
            yield "screen_power", c, t
            yield "screen_min", c, t


def logits(sim, kin):
    return {"dot": 2*sim.sum(-1)-8, "min": 4*sim[..., 1:].min(-1)-4,
            "power": np.log(kin[0])}


def read(sim, values, cfg, kin, logs):
    name, c, t = cfg
    rule = name.removeprefix("screen_")
    if rule in ("dot", "kpa"):
        return reference(sim, values, cfg, kin)
    mask = sim[..., 0] >= c
    w = np.exp(logs[rule]*t)*mask
    denom = w.sum(-1)
    norm = 1/np.where(denom > 0, denom, 1)
    if rule == "power":
        norm *= (kin[0]*mask).sum(-1)/(1+(kin[1]*mask).sum(-1))
    return (w @ values)*norm[:, None]


def calibration(q, bank, labels):
    x = similarities(q, bank[0])
    kin = terms(x)
    logs = logits(x, kin)
    correct = {}
    for family in FAMILIES:
        group = [cfg for cfg in grid() if cfg[0] == family]
        for t in sorted({cfg[2] for cfg in group}):
            rule = family.removeprefix("screen_")
            w = kin[0] if rule == "kpa" else np.exp(t*logs[rule])
            for cfg in group:
                if cfg[2] == t:
                    pred = classify((w*(x[..., 0] >= cfg[1])) @ bank[1])
                    correct[cfg] = int((pred == labels).sum())
    return correct


def choose(scores):
    def best(f, mask=None):
        return max((cfg for cfg in scores if cfg[0] == f and (mask is None or cfg[1] == mask)),
                   key=lambda cfg: (scores[cfg], cfg[1], -cfg[2]))
    chosen = {f: best(f) for f in FAMILIES}
    chosen["same_power_dot"] = best("screen_dot", chosen["screen_power"][1])
    chosen["same_native_dot"] = best("screen_dot", chosen["screen_kpa"][1])
    chosen["native_dot"] = ("dot", -2., 1.)
    return dict(validation=[dict(config=k, correct=v) for k, v in scores.items()], selected=chosen)


def predict(q, bank, selected):
    sim = similarities(q, bank[0])
    kin = terms(sim)
    logs = logits(sim, kin)
    outs = {m: read(sim, bank[1], cfg, kin, logs) for m, cfg in selected.items()}
    counts = {m: int((sim[..., 0] >= cfg[1]).sum()) for m, cfg in selected.items()}
    return outs, counts


def assess(q, bank, labels, selected):
    predictions = {m: [] for m in selected}
    kept = {m: 0 for m in selected}
    for i in range(0, len(q), 128):
        outputs, counts = predict(q[i:i+128], bank, selected)
        for m in selected:
            predictions[m].append(classify(outputs[m]))
            kept[m] += counts[m]
    pred = {m: np.concatenate(parts) for m, parts in predictions.items()}
    result = {}
    for m, p in pred.items():
        ok = p == labels
        row = dict(correct=int(ok.sum()), empty=int((p == -1).sum()), kept=kept[m])
        for control in ("dot", "screen_dot", "same_power_dot", "screen_min"):
            ref = pred[control] == labels
            row[control] = dict(wins=int((ok & ~ref).sum()), losses=int((~ok & ref).sum()))
        result[m] = row
    return result


def digits(path, layout):
    images, y = load(path)
    x = features(images, layout)
    return x, (x[:N], np.eye(10)[y[:N]]), y


def run(path):
    data = {}
    for layout in ("quadrants", "haar"):
        x, bank, labels = digits(path, layout)
        val = SPLITS["validation"]
        record = choose(calibration(x[val], bank, labels[val]))
        for split in ("new", "official"):
            s = SPLITS[split]
            record[split] = assess(x[s], bank, labels[s], record["selected"])
        data[layout] = record
    scores = {cfg: 0 for cfg in grid()}
    for seed in SEEDS:
        q, bank, labels = synthetic(seed)
        for cfg, count in calibration(q[:256], bank, labels[:256]).items():
            scores[cfg] += count
    record = choose(scores)
    for key in ("contrast", "ordinary"):
        rows = []
        for seed in SEEDS:
            q, bank, labels = synthetic(seed, key == "ordinary")
            rows.append(assess(q[256:], bank, labels[256:], record["selected"]))
        record[key] = dict(seeds=SEEDS, rows=rows,
                           totals={m: {k: sum(r[m][k] for r in rows) for k in ("correct", "empty", "kept")}
                                   for m in record["selected"]})
    data["synthetic"] = record
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    print(json.dumps(run(parser.parse_args().archive), indent=2, allow_nan=False))
