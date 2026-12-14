"""Do multiplicative key codes resolve recurrent interference under noisy reads?"""
import json
from statistics import mean

import numpy as np

from scripts.kpa_write_probe import SIZES, latest, stream, unit

SEEDS = tuple(range(9001, 9013))
NOISE = (0., .15, .55)
RULES = ("raw", "sum_sign", "bind", "fourier")


def encode(x, proj):
    fields = np.einsum("nfd,fdh->nfh", x, proj)
    total = fields.sum(axis=1)
    freq = .5*total[:, :32]
    return dict(raw=unit(x.reshape(len(x), 64)),
                sum_sign=np.where(total >= 0, 1., -1.)/8,
                bind=np.where(fields >= 0, 1., -1.).prod(axis=1)/8,
                fourier=np.concatenate([np.sin(freq), np.cos(freq)], axis=1)/np.sqrt(32.))


def update(k, v):
    state = np.zeros((64, 64))
    for key, value in zip(k, v):
        state += np.outer(key, value-key @ state)
    return state


def trial(seed, n):
    keys, _, ids, valid = stream(n, seed, False)
    last = latest(n, ids, valid)
    active = last >= 0
    rng = np.random.default_rng([seed, n, 3])
    codebook = unit(rng.normal(size=(256, 64)))
    values = rng.integers(256, size=len(ids))
    proj = rng.normal(size=(4, 16, 64))
    noise = rng.normal(size=keys.shape)
    expected = values[last[active]]
    row = dict(seed=seed, touched=int(active.sum()))
    for case, x in (("grouped", keys), ("independent", 4*unit(rng.normal(size=keys.shape)))):
        codes = encode(x, proj)
        states = {k: update(v[ids[valid]], codebook[values[valid]]) for k, v in codes.items()}
        row[case] = {}
        for sigma in NOISE:
            q = encode(4*unit(x+sigma*noise)[active], proj)
            scores = {k: float(np.mean((q[k] @ states[k] @ codebook.T).argmax(1) == expected))
                      for k in RULES}
            retrieved = (q["raw"] @ codes["raw"].T).argmax(1)
            matched = last[retrieved]
            scores["table"] = float(np.mean((matched >= 0) & (values[matched] == expected)))
            row[case][str(sigma)] = scores
    return row


def run():
    data = {}
    for n in SIZES:
        rows = [trial(s, n) for s in SEEDS]
        summary = {case: {str(noise): {k: mean(r[case][str(noise)][k] for r in rows)
                                      for k in (*RULES, "table")} for noise in NOISE}
                   for case in ("grouped", "independent")}
        data[str(n)] = dict(rows=rows, summary=summary)
    def gain(n, case, key):
        scores = data[str(n)]["summary"][case]["0.55"]
        return scores[key]-scores["raw"]
    advance = {k: all(gain(n, "grouped", k) >= .10 and gain(n, "independent", k) >= -.02
                      for n in (32, 128)) for k in RULES[1:]}
    return dict(seeds=list(SEEDS), sizes=data, advance=advance)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
