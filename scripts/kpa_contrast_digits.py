"""Independent real-image check of the fixed query/key scoring rules."""
from hashlib import sha256
import json

import numpy as np
from sklearn.datasets import load_digits

from scripts.kpa_contrast import G0, G1, unit

EXPONENTS = (.25, .5, 1, 2, 4, 8, 16, 32)
KEYS, VAL = 899, 300


def quadrants(images):
    x = images-images[:KEYS].mean(axis=0)
    blocks = x.reshape(-1, 2, 4, 2, 4).transpose(0, 1, 3, 2, 4)
    return 4*unit(blocks.reshape(-1, 4, 16))


def scores(q, k):
    dots = np.stack([q[:, i] @ k[:, i].T for i in range(4)], axis=-1)
    yield "dot", dots.sum(-1)/8
    yield "minimum", dots[..., 1:].min(-1)/16
    rates = np.logaddexp(0., dots/4)
    on = rates+1e-4
    distance = np.maximum(0., 2-dots/8)
    for name, g in (("no_distance", 0.), ("kpa", G1)):
        log_eta = np.log(on/(on+G0+g*distance))
        yield name, np.log(rates[..., 0])+log_eta[..., 1:].sum(-1)
    yield "cyclic", np.log(rates).mean(-1)+.75*log_eta.sum(-1)


def run():
    images, targets = load_digits(return_X_y=True)
    x = quadrants(images)
    values = np.eye(10)[targets[:KEYS]]
    labels = targets[KEYS:]
    rows = {}
    baseline = {}
    for name, log_weight in scores(x[KEYS:], x[:KEYS]):
        # Row factors are positive and shared by every label, so they cannot
        # affect the winning class, even when raising weights to a power.
        centered = log_weight-log_weight.max(1, keepdims=True)

        def correct(a, part):
            return (np.exp(a*centered[part]) @ values).argmax(1) == labels[part]

        validation = [int(correct(a, slice(VAL)).sum()) for a in EXPONENTS]
        best = EXPONENTS[np.argmax(validation)]
        row = dict(validation=validation, exponent=best,
                   nearest=int((targets[log_weight[VAL:].argmax(1)] == labels[VAL:]).sum()))
        for mode, a in (("native", 1.), ("selected", best)):
            hit = correct(a, slice(VAL, None))
            if name == "dot":
                baseline[mode] = hit
            ref = baseline[mode]
            row[mode] = dict(correct=int(hit.sum()), wins=int((hit & ~ref).sum()),
                             losses=int((~hit & ref).sum()))
        rows[name] = row
    return dict(keys=KEYS, validation=VAL, queries=len(labels)-VAL,
                data_sha256=sha256(images.astype("u1").tobytes()+targets.astype("u1").tobytes()).hexdigest(),
                exponents=EXPONENTS, results=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
