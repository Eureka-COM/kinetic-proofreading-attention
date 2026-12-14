"""Single-head, fixed key bank, no learned model. See research/kpa_screen/PROTOCOL.md."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.kpa_contrast import G0, G1, unit

DIGEST = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
MASKS = (.2, .35, .5, .6, .7, .8)
TEMPS = (.25, .5, 1., 2., 4., 8.)
N = 2048
SPLITS = {"validation": slice(N, 2560), "new": slice(2560, 3823), "official": slice(3823, None)}


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI archive")
    with ZipFile(path) as archive:
        rows = np.vstack([np.loadtxt(archive.open("optdigits."+s), delimiter=",")
                          for s in ("tra", "tes")])
    assert rows.shape == (5620, 65)
    return rows[:, :-1].reshape(-1, 8, 8), rows[:, -1].astype(int)


def features(images, layout):
    x = images-images[:N].mean(axis=0)
    if layout == "quadrants":
        blocks = x.reshape(-1, 2, 4, 2, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 4, 16)
    elif layout == "haar":
        patches = x.reshape(-1, 4, 2, 4, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 16, 4)
        h = np.array([[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]])/2
        blocks = h @ patches.transpose(0, 2, 1)
    else:
        raise ValueError(layout)
    return np.ascontiguousarray(4*unit(blocks))


def configs():
    for t in TEMPS:
        yield ("dot", -2., t)
    yield ("kpa", -2., 1.)
    for c in MASKS:
        yield ("screen_kpa", c, 1.)
        for t in TEMPS:
            yield ("screen_dot", c, t)


def similarities(q, k):
    return np.stack([q[:, i] @ k[:, i].T/16 for i in range(4)], axis=-1)


def terms(x):
    bind = np.logaddexp(0., 4*x[..., 0])
    on = np.logaddexp(0., 4*x[..., 1:])+1e-4
    total = on + G0 + G1*(2-2*x[..., 1:])
    surv = (on/total).cumprod(-1)
    return bind*surv[..., -1], bind*(surv/total).sum(-1)


def reference(x, v, cfg, kinetic=None):
    name, threshold, t = cfg
    keep = x[..., 0] >= threshold
    if name.endswith("dot"):
        # Score upper bound is 8 since each slice has norm four.
        weight = np.exp((2*x.sum(-1)-8)*t)*keep
        denom = weight.sum(-1)
        denom[denom == 0] = 1
    else:
        flux, load = kinetic if kinetic is not None else terms(x)
        weight = flux*keep
        denom = 1+(load*keep).sum(-1)
    return (weight @ v)/denom[:, None]


def classify(out):
    return np.where(out.max(-1) > 0, out.argmax(-1), -1)


def calibrate(x, values, labels):
    sim = similarities(x, values[0])
    kinetic = terms(sim)
    grid = []
    for cfg in configs():
        out = reference(sim, values[1], cfg, kinetic)
        grid.append(dict(config=cfg, correct=int((classify(out) == labels).sum())))
    best = {}
    for family in ("dot", "kpa", "screen_kpa", "screen_dot"):
        options = [r for r in grid if r["config"][0] == family]
        best[family] = max(options, key=lambda r: (r["correct"], r["config"][1], -r["config"][2]))["config"]
    c = best["screen_kpa"][1]
    same = [r for r in grid if r["config"][:2] == ("screen_dot", c)]
    best["same_mask_dot"] = max(same, key=lambda r: r["correct"])["config"]
    best["native_dot"] = ("dot", -2., 1.)
    return grid, best


def evaluate(x, v, labels, selected):
    parts = {name: [] for name in selected}
    kept = {name: 0 for name in selected}
    for start in range(0, len(x), 128):
        sim = similarities(x[start:start+128], v[0])
        kinetic = terms(sim)
        for name, cfg in selected.items():
            parts[name].append(reference(sim, v[1], cfg, kinetic))
            kept[name] += int((sim[..., 0] >= cfg[1]).sum())
    outputs = {m: np.vstack(a) for m, a in parts.items()}
    pred = {m: classify(o) for m, o in outputs.items()}
    result = {}
    for m, p in pred.items():
        ok = p == labels
        row = dict(correct=int(ok.sum()), empty=int((p == -1).sum()), fraction=kept[m]/(len(x)*len(v[0])))
        for control in ("dot", "screen_dot", "same_mask_dot"):
            ref = pred[control] == labels
            row[control] = dict(wins=int((ok & ~ref).sum()), losses=int((~ok & ref).sum()))
        result[m] = row
    return result, outputs


def run(path):
    images, y = load(path)
    data = {}
    for layout in ("quadrants", "haar"):
        x = features(images, layout)
        values = x[:N], np.eye(10)[y[:N]]
        val = SPLITS["validation"]
        grid, selected = calibrate(x[val], values, y[val])
        result = dict(grid=grid, selected=selected)
        for key in ("new", "official"):
            part = SPLITS[key]
            result[key] = evaluate(x[part], values, y[part], selected)[0]
        data[layout] = result
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    print(json.dumps(run(parser.parse_args().archive), indent=2, allow_nan=False))
