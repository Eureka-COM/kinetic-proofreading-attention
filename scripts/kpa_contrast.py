"""Fixed-representation separation of a single affine logit and KPA."""
from itertools import product
import json
from statistics import mean

import numpy as np

C = .25
G0, G1 = np.logaddexp(0., -1.) + .001, np.log(2.)
SEEDS = tuple(range(42001, 42013))
N = 256
PRIMARY = (.65, 0., .25)
GRID = tuple(product((0., .30, .65), (-.10, 0., .10), (0., .25, .55)))


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def pairs(signs, contrast, shift=0.):
    """Both sign orbits have the same center at zero shift, including per slice."""
    n = len(signs)
    q = np.zeros((n, 4, 16))
    q[..., 0] = 4
    k = np.zeros((n, 2, 4, 16))
    k[..., 0] = C
    k[..., 1] = np.sqrt(1-C*C)
    middle = k[:, :, 1:3]
    middle[..., 1] = np.sqrt(C-C*C)
    middle[:, 0, :, 2] = signs[:, :1]*np.sqrt(1-C)
    offset = signs[:, 1:] * np.array([contrast, -contrast])
    foil = middle[:, 1]
    foil[..., 0] += offset
    foil[..., 1] -= offset*C/np.sqrt(C-C*C)
    foil[..., 3] = signs[:, 1:]*np.sqrt(max(0., 1-C-contrast**2/(1-C)))
    if shift:
        foil[..., 0] += shift
        foil[..., 1:] = unit(foil[..., 1:])*np.sqrt(1-foil[..., :1]**2)
    return q, 4*k


def rotate(q, keys, matrix):
    def transform(x):
        return (x.reshape(-1, 64) @ matrix).reshape(x.shape)
    return transform(q), transform(keys)


def weights(q, keys, linear):
    dot = (q[:, None]*keys).sum(-1)
    dist = ((q[:, None]-keys)**2).mean(-1)
    cos = (unit(q[:, None])*unit(keys)).sum(-1)
    logits = dict(dot=dot.sum(-1)/8, rbf=-dist.sum(-1),
                  affine=keys.reshape(len(keys), 2, 64) @ linear,
                  minimum=cos[..., 1:].min(-1))
    out = {}
    for name, x in logits.items():
        z = np.exp(x-x.max(1, keepdims=True))
        out[name] = z/z.sum(1, keepdims=True)
    rates = np.logaddexp(0., dot/4)
    on = rates[..., 1:]+1e-4
    for name, g in (("kpa", G1), ("no_distance", 0.)):
        total = on + G0 + g*dist[..., 1:]
        survival = np.cumprod(on/total, axis=-1)
        load = rates[..., 0]*(survival/total).sum(-1)
        out[name] = rates[..., 0]*survival[..., -1]/(1+load.sum(1, keepdims=True))
    return out


def metrics(w):
    mass = w.sum(1)
    share = w[:, 0]/mass
    return dict(preference=float(((share > .5+1e-12) + .5*(abs(share-.5) <= 1e-12)).mean()),
                share=float(share.mean()), mass=float(mass.mean()))


def trial(seed):
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=(N, 2))
    noise = rng.normal(size=(N, 2, 4, 16))
    linear = rng.normal(size=64)/8
    qmat, r = np.linalg.qr(rng.normal(size=(64, 64)))
    matrix = qmat*np.sign(np.diag(r))
    rows = []
    for contrast, shift, sigma in GRID:
        q, k = pairs(signs, contrast, shift)
        k = 4*unit(k+sigma*noise)
        for rotated in (False, True):
            coords = rotate(q, k, matrix) if rotated else (q, k)
            scores = weights(*coords, linear)
            rows.append({name: metrics(w) for name, w in scores.items()})
    return rows


def run():
    q, k = pairs(np.array(list(product((-1, 1), repeat=2))), PRIMARY[0])
    exact = weights(q, k, np.random.default_rng(42000).normal(size=64)/8)
    raw = [trial(s) for s in SEEDS]
    rows = []
    cases = product(GRID, (False, True))
    for i, ((contrast, shift, noise), rotated) in enumerate(cases):
        seeds = [r[i] for r in raw]
        summary = {m: {stat: mean(r[m][stat] for r in seeds) for stat in seeds[0][m]}
                   for m in exact}
        diffs = {m: [r["kpa"]["preference"]-r[m]["preference"] for r in seeds]
                 for m in ("dot", "minimum")}
        rows.append(dict(contrast=contrast, shift=shift, noise=noise, rotated=rotated,
                         summary=summary, differences=diffs))
    primary = rows[2*GRID.index(PRIMARY)]
    return dict(seeds=SEEDS, per_seed=N, exact={m: metrics(w) for m, w in exact.items()},
                primary=primary,
                passes={m: min(primary["differences"][m]) >= margin
                        for m, margin in (("dot", .20), ("minimum", .05))}, rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
