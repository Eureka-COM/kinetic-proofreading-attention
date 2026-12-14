"""Can independent observations rescue rejection of very similar missing keys?"""
import json
from statistics import mean

import numpy as np

from scripts.kpa_slot_probe import pack, unpack
from scripts.kpa_slot_stress import queries
from scripts.kpa_write_probe import routes, unit

CALIBRATE = tuple(range(31001, 31009))
TEST = tuple(range(31101, 31113))
COUNTS = (1, 4, 16)
CORRELATIONS = (0., .5, 1.)
BITS = (2, 32)


def observations(seed):
    keys, ids, valid, q, shared = queries(seed, .8)
    rng = np.random.default_rng([seed, 17])
    total = np.zeros_like(q)
    for n in range(1, max(COUNTS)+1):
        total += .55*rng.normal(size=q.shape)
        if n in COUNTS:
            for rho in CORRELATIONS:
                # All observations reuse the same latent address. Their Gaussian
                # errors share a rho fraction of the marginal variance.
                x = q + np.sqrt(rho)*shared + np.sqrt(1-rho)*total/n
                yield n, rho, keys, ids, valid, 4*unit(x)


def measure(seeds, thresholds=None):
    groups = {}
    for seed in seeds:
        for n, rho, keys, ids, valid, x in observations(seed):
            for bits in BITS:
                label = f"{bits}/{rho}/{n}"
                _, candidates = routes(unpack(pack(keys, bits), bits), x)
                group = groups.setdefault(label, {})
                for rule, (pred, score) in candidates.items():
                    if thresholds is None:
                        result = score[~valid]
                    else:
                        accept = score >= thresholds[label][rule]
                        result = dict(seed=seed, correct=float((accept & (pred == ids))[valid].mean()),
                                      spurious=float(accept[~valid].mean()))
                    group.setdefault(rule, []).append(result)
    return groups


def cutoff(scores):
    ordered = np.sort(np.concatenate(scores))
    # Exclude the first disallowed score, even if multiple scores tie there.
    return float(np.nextafter(ordered[-1-int(.008*len(ordered))], np.inf))


def run():
    limits = {label: {rule: cutoff(samples) for rule, samples in group.items()}
              for label, group in measure(CALIBRATE).items()}
    rows = measure(TEST, limits)
    summary = {}
    for label, group in rows.items():
        summary[label] = {}
        for rule, results in group.items():
            stats = {k: mean(r[k] for r in results) for k in ("correct", "spurious")}
            stats["pass"] = stats["correct"] >= .90 and stats["spurious"] <= .01
            summary[label][rule] = stats
    return dict(calibration_seeds=CALIBRATE, test_seeds=TEST, thresholds=limits,
                summary=summary, rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
