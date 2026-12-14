"""Independent query stream and correlated missing keys, frozen two-bit thresholds."""
import json
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.kpa_slot_probe import COUNT, pack, unpack
from scripts.kpa_write_probe import LENGTH, addresses, routes, unit

SEEDS = tuple(range(22101, 22113))
COSINES = (0., .5, .8)


def queries(seed, rho):
    rng = np.random.default_rng(seed)
    keys, _ = addresses(COUNT, rng)
    ids = rng.integers(COUNT, size=LENGTH)
    valid = rng.permutation(LENGTH) < LENGTH//2
    q = keys[ids].copy()
    f = rng.integers(4, size=(~valid).sum())
    src = q[~valid, f]/4
    z = rng.normal(size=src.shape)
    orthogonal = unit(z-src*(z*src).sum(-1, keepdims=True))
    q[~valid, f] = 4*(rho*src+np.sqrt(1-rho*rho)*orthogonal)
    noise = .55*rng.normal(size=q.shape)
    return keys, ids, valid, q, noise


def run(limits):
    out = {}
    for rho in COSINES:
        rows = []
        for seed in SEEDS:
            keys, ids, valid, q, noise = queries(seed, rho)
            _, choice = routes(unpack(pack(keys, 2), 2), 4*unit(q+noise))
            rates = {}
            for m, (pred, score) in choice.items():
                ok = score >= limits[m]
                rates[m] = dict(correct=float((ok & (pred == ids))[valid].mean()),
                                spurious=float(ok[~valid].mean()))
            rows.append(dict(seed=seed, rules=rates))
        summary = {m: {k: mean(r["rules"][m][k] for r in rows) for k in ("correct", "spurious")}
                   for m in limits}
        out[str(rho)] = dict(rows=rows, summary=summary)
    return out


if __name__ == "__main__":
    data = json.loads(Path("research/kpa_directions/slots.json").read_text())
    print(json.dumps(run(data["2"]["thresholds"]), indent=2, allow_nan=False))
