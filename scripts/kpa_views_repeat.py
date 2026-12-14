"""Post-hoc split sensitivity and per-subject error accounting."""
import argparse
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np

from scripts.bench_kpa_views import benchmark, build
from scripts.kpa_screen import classify, similarities
from scripts.kpa_screen_followup import predict
from scripts.kpa_views import ROOT, archive, choose, dataset, evaluate, grid_counts

SEEDS = range(61501, 61521)
PRIMARY = ("dot", "screen_dot", "screen_min", "screen_power")


def repeat(path, kernels, seed):
    bank, val, test = dataset(path, "digits", seed)
    all_cfg = choose(*grid_counts(bank, *val))
    cfg = {m: all_cfg[m] for m in PRIMARY}
    rows = evaluate(bank, *test, cfg)
    times = benchmark(kernels, test[0], bank, cfg)
    return dict(seed=seed, selected=cfg,
                correct={m: row["correct"] for m, row in rows.items()},
                kept={m: row["kept"] for m, row in rows.items()},
                wall_us={m: times[m if m == "dot" else m+"_int8"]["wall"] for m in cfg})


def subjects(path):
    with archive(path, "240") as outer:
        with ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
            ids = np.loadtxt(inner.open("UCI HAR Dataset/test/subject_test.txt"), dtype=int)
    bank, _, (q, labels) = dataset(path, "har")
    cfg = json.loads((ROOT/"results.json").read_text())["har"]["selected"]
    selected = {m: cfg[m] for m in PRIMARY}
    cutoff = cfg["screen_power"][1]
    pred = {m: [] for m in selected}
    available = []
    for i in range(0, len(q), 64):
        xs = q[i:i+64]
        outputs, _ = predict(xs, bank, selected)
        for m, y in outputs.items():
            pred[m].append(classify(y))
        mask = similarities(xs, bank[0])[..., 0] >= cutoff
        same = bank[1].argmax(1)[None, :] == labels[i:i+64, None]
        available.append((mask & same).any(1))
    available = np.concatenate(available)
    pred = {m: np.concatenate(rows) for m, rows in pred.items()}
    empty = pred["screen_power"] == -1
    rows = []
    for s in np.unique(ids):
        part = ids == s
        rows.append(dict(subject=int(s), count=int(part.sum()), empty=int(empty[part].sum()),
                         nonempty_without_class=int((part & ~empty & ~available).sum()),
                         correct={m: int(((v == labels) & part).sum()) for m, v in pred.items()}))
    return rows


def run(path, tmp):
    kernels = build(tmp)
    rows = [repeat(path, kernels, seed) for seed in SEEDS]
    return {"digits": rows, "har": subjects(path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(args.path, tmp), indent=2, allow_nan=False))
