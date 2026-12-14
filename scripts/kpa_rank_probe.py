"""Optimistic refinement counts for exact top-four, not a decoding benchmark."""
import json

import numpy as np

TILE = 32
K = 4
G0, G1 = np.logaddexp(0., -1.)+.001, np.log(2.)


def bounds(q, keys):
    # Dense computation is intentionally retained to measure an ideal frontier.
    dot = np.einsum("qfd,kfd->qkf", q, keys)
    qnorm = np.linalg.norm(q, axis=-1)[:, None, :]
    knorm = np.linalg.norm(keys, axis=-1)[None, :, :]
    high = qnorm*knorm
    dist = np.maximum(0., (qnorm*qnorm+knorm*knorm-2*dot)/16)
    low_dist = (qnorm-knorm)**2/16

    def rates(s, d):
        on = np.logaddexp(0., s[..., 1:]/4)+1.e-4
        return on/(on+G0+G1*d[..., 1:])

    actual, upper = rates(dot, dist), rates(high, low_dist)
    mass = np.logaddexp(0., dot[..., 0]/4)
    plain, norms, cosine = [], [], []
    for m in range(3):
        plain.append(mass)
        norms.append(mass*upper[..., m:].prod(-1))
        cosine.append(dot[..., :m+1].sum(-1)+high[..., m+1:].sum(-1))
        mass = mass*actual[..., m]
    return {"flux": (mass, plain), "flux_norm": (mass, norms),
            "dot_norm": (dot.sum(-1), cosine)}


def tally(score, stages, norm_count):
    # With a best-first queue, every partial score above the kth final score
    # must be refined. The dense kth threshold is an oracle for this count.
    cutoff = np.partition(score, -K, axis=1)[:, -K, None]
    alive = np.ones_like(score, dtype=bool)
    pairs, tiles = [], []
    for ub in stages:
        if np.any(ub+1e-10 < score):
            raise ValueError("bound violated")
        alive &= ub+1e-10 >= cutoff
        pairs.append(float(alive.mean()))
        tiles.append(float(alive.reshape(len(score), -1, TILE).any(-1).mean()))
    if not np.all(alive[score >= cutoff]):
        raise ValueError("top k changed")
    return dict(pairs=pairs, tiles=tiles,
                pair_fraction=(1+sum(pairs))/4+norm_count/64,
                tile_fraction=(1+sum(tiles))/4+norm_count/64)


def run():
    out = {}
    for n in (2048, 8192):
        rng = np.random.default_rng(n+13)
        keys = rng.normal(size=(n, 4, 16))
        ids = rng.choice(n, size=48, replace=False)
        q = keys[ids]+.55*rng.normal(size=(len(ids), 4, 16))
        rows = {}
        for name, (score, stages) in bounds(q, keys).items():
            row = tally(score, stages, 0 if name == "flux" else 3)
            row["matching_key_in_top4"] = float(np.mean(
                score[np.arange(len(ids)), ids] >= np.partition(score, -K, axis=1)[:, -K]))
            rows[name] = row
        out[str(n)] = rows
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
