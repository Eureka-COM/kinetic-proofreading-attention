"""Countercheck the recurrent results with a bit-packed, directly editable table."""
import json
import math
from statistics import mean

import numpy as np

from scripts.kpa_write_probe import KPA, SIMPLE, routes, stream, unit

COUNT = 512
SEEDS = tuple(range(16101, 16113))
BITS = (1, 2, 32)


def pack(keys, bits):
    if bits == 32:
        return keys.astype(np.float32)
    if bits not in (1, 2):
        raise ValueError(bits)
    code = (keys >= 0).astype(np.uint8) if bits == 1 else np.digitize(keys, [-1., 0., 1.]).astype(np.uint8)
    return np.packbits((code[..., None] >> np.arange(bits)) & 1, axis=None)


def unpack(data, bits):
    if bits == 32:
        return data.astype(np.float64)
    planes = np.unpackbits(data).reshape(-1, 4, 16, bits)
    return 4*unit(planes @ (1 << np.arange(bits))-(2**bits-1)*.5)


def lookup(seed, bits):
    keys, q, ids, valid = stream(COUNT, seed, False)
    packed = pack(keys, bits)
    payload = np.zeros(COUNT, dtype=np.uint8)
    presence = np.zeros(COUNT//8, dtype=np.uint8)
    labels = np.random.default_rng([seed, 10]).integers(256, size=len(ids), dtype=np.uint8)
    # Keep an independent oracle in the test harness, not the table.
    truth = {}
    for i, slot in enumerate(ids):
        if valid[i]:
            payload[slot] = labels[i]
            presence[slot//8] |= 1 << (slot % 8)
            truth[slot] = labels[i]
    live = np.flatnonzero(np.unpackbits(presence, bitorder="little"))
    assert set(live) == set(truth) and all(payload[j] == truth[j] for j in live)
    # Every positive addresses a populated slot. Inference receives q only.
    cols, options = routes(unpack(packed, bits)[live], q)
    return (packed.nbytes+payload.nbytes+presence.nbytes, ids, valid,
            {k: (live[pred], score) for k, (pred, score) in options.items()},
            float(np.mean(np.any(live[cols[valid]] == ids[valid, None], axis=1))))


def measure(bits):
    size, ids, valid, rules, _ = lookup(16001, bits)
    need = math.ceil(.95*valid.sum())
    thresholds = {}
    for m, (pred, score) in rules.items():
        pos = np.sort(score[valid & (ids == pred)])
        thresholds[m] = float(pos[-need]) if len(pos) >= need else None
    rows = []
    for seed in SEEDS:
        _, ids, valid, rules, recall = lookup(seed, bits)
        stats = {}
        for m, (pred, score) in rules.items():
            accept = score >= thresholds[m] if thresholds[m] is not None else np.ones_like(valid)
            stats[m] = dict(top1=float((ids == pred)[valid].mean()),
                            correct=float((accept & (ids == pred))[valid].mean()),
                            spurious=float(accept[~valid].mean()))
        rows.append(dict(seed=seed, shortlist=recall, rules=stats))
    summary = {}
    for m in SIMPLE+KPA:
        v = {k: mean(r["rules"][m][k] for r in rows) for k in ("top1", "correct", "spurious")}
        v["advance"] = size <= 16384 and v["top1"] >= .95 and v["correct"] >= .90 and v["spurious"] <= .01
        summary[m] = v
    return dict(bytes=size, thresholds=thresholds, rows=rows, summary=summary)


if __name__ == "__main__":
    print(json.dumps({str(b): measure(b) for b in BITS}, indent=2, allow_nan=False))
