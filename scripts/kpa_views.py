"""Independent multi-view datasets and calibration for screened attention."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.kpa_contrast import unit
from scripts.kpa_screen import classify, similarities, terms
from scripts.kpa_screen_followup import logits, predict

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_views"
HASHES = {"72": "898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd",
          "240": "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"}
MASKS = np.array([.2, .35, .5, .6, .7, .8, .85, .9])
POWERS = (.25, .5, 1., 2., 4., 8., 16.)
GROUPS = ("digits", "har")


def archive(path, number):
    f = path/(number+".zip")
    with f.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != HASHES[number]:
            raise ValueError(f"Unexpected archive {f}")
    return ZipFile(f)


def digit_views(path, seed=61403):
    with archive(path, "72") as z:
        views = [np.loadtxt(z.open("mfeat-"+key)) for key in ("pix", "fac", "fou", "zer")]
    y = np.repeat(np.arange(10), 200)
    rng = np.random.default_rng(seed)
    index = np.stack([rng.permutation(200)+200*i for i in range(10)])
    return views, y, tuple(a.ravel() for a in np.split(index, (100, 140), axis=1))


def har_views(path):
    with archive(path, "240") as outer:
        data = io.BytesIO(outer.read("UCI HAR Dataset.zip"))
    with ZipFile(data) as z:
        def read(name):
            return z.open("UCI HAR Dataset/"+name+".txt")

        names = [line.decode().split()[1] for line in read("features")]

        def both(key):
            return np.concatenate([np.loadtxt(read(f"{s}/{key}_{s}")) for s in ("train", "test")])

        x, y = both("X"), both("y").astype(int)-1
        train, test = (np.loadtxt(read(f"{s}/subject_{s}"), dtype=int) for s in ("train", "test"))
    assert not set(train) & set(test)
    val = np.isin(train, np.unique(train)[-4:])
    parts = np.flatnonzero(~val), np.flatnonzero(val), len(train)+np.arange(len(test))
    views = [x[:, [i for i, key in enumerate(names) if key.startswith(prefix) and sensor in key]]
             for prefix, sensor in [("t", "Acc"), ("f", "Acc"), ("t", "Gyro"), ("f", "Gyro")]]
    return views, y, parts


def project(view, ids):
    rows = view[ids]
    scale = rows.std(axis=0)
    x = (view-rows.mean(axis=0))/np.where(scale > 1e-12, scale, 1.)
    _, _, vt = np.linalg.svd(x[ids], full_matrices=False)
    return 4*unit(x @ vt[:16].T)


def dataset(path, group, seed=61403):
    views, y, (ids, val, test) = {"digits": lambda: digit_views(path, seed), "har": lambda: har_views(path)}[group]()
    features = np.stack([project(v, ids) for v in views], axis=1)
    assert np.isfinite(features).all()
    return (features[ids], np.eye(10)[y[ids]]), (features[val], y[val]), (features[test], y[test])


def grid_counts(bank, q, labels):
    """Accumulate all masks in one sweep over score bins per temperature."""
    keys, values = bank
    keys_y = values.argmax(1)
    hits = {f: np.zeros((len(POWERS), len(MASKS)+1), int) for f in ("dot", "min", "power")}
    kept = np.zeros(len(MASKS)+1, np.int64)
    for start in range(0, len(q), 64):
        sl = slice(start, start+64)
        sim = similarities(q[sl], keys)
        bins = np.searchsorted(MASKS, sim[..., 0], side="right")
        kept += np.bincount(bins.ravel(), minlength=len(kept))[::-1].cumsum()[::-1]
        buckets = (np.arange(len(sim))[:, None]*len(kept)+bins)*10+keys_y
        for method, logw in logits(sim, terms(sim)).items():
            for i, t in enumerate(POWERS):
                vote = np.bincount(buckets.ravel(), np.exp(t*logw).ravel(),
                                   minlength=len(sim)*len(kept)*10).reshape(len(sim), len(kept), 10)
                score = vote[:, ::-1].cumsum(1)[:, ::-1]
                pred = np.where(score.max(-1) > 0, score.argmax(-1), -1)
                hits[method][i] += (pred == labels[sl, None]).sum(0)
    return hits, kept


def choose(hits, kept):
    def best(method, cols):
        i, j = max(((i, j) for i in range(len(POWERS)) for j in cols),
                   key=lambda pair: (hits[method][pair], -kept[pair[1]], -pair[0]))
        return (("screen_" if j else "")+method, float(MASKS[j-1]) if j else -2., POWERS[i])

    screened = range(1, len(kept))
    cfg = dict(dot=best("dot", [0]), kpa=("kpa", -2., 1.), power=best("power", [0]))
    for m in ("dot", "min", "power"):
        cfg["screen_"+m] = best(m, screened)
    j = int(np.searchsorted(MASKS, cfg["screen_power"][1]))+1
    for m in ("dot", "min"):
        cfg["matched_"+m] = best(m, [j])
    return cfg


def paired(pred, labels):
    result = {}
    for name, values in pred.items():
        ok = values == labels
        row = dict(correct=int(ok.sum()), empty=int((values == -1).sum()))
        for m in ("dot", "screen_dot", "screen_min", "matched_dot", "matched_min"):
            if m not in pred:
                continue
            base = pred[m] == labels
            row[m] = dict(wins=int((ok & ~base).sum()), losses=int((base & ~ok).sum()))
        result[name] = row
    return result


def evaluate(bank, q, labels, selected):
    guesses = {m: [] for m in selected}
    kept = {m: 0 for m in selected}
    for i in range(0, len(q), 64):
        output, counts = predict(q[i:i+64], bank, selected)
        for m in selected:
            guesses[m].append(classify(output[m]))
            kept[m] += counts[m]
    rows = paired({m: np.concatenate(x) for m, x in guesses.items()}, labels)
    for m in selected:
        rows[m]["kept"] = kept[m]
    return rows


def run(path):
    data = {}
    for group in GROUPS:
        bank, val, test = dataset(path, group)
        hits, kept = grid_counts(bank, *val)
        cfg = choose(hits, kept)
        data[group] = dict(keys=len(bank[0]), calibration=len(val[1]), queries=len(test[1]),
                           thresholds=MASKS.tolist(), powers=POWERS, calibration_kept=kept.tolist(),
                           calibration_hits={k: v.tolist() for k, v in hits.items()},
                           selected=cfg, results=evaluate(bank, *test, cfg))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    print(json.dumps(run(parser.parse_args().path), indent=2, allow_nan=False))
