"""Frozen settings on fresh, perturbed queries without constructed logit ties."""
import json
from pathlib import Path

import numpy as np

from scripts.kpa_contrast import unit
from scripts.kpa_screen_followup import synthetic, assess

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_screen"
SEEDS = tuple(range(53001, 53013))


def noisy(seed):
    q, bank, labels = synthetic(seed)
    rng = np.random.default_rng([seed, 23])
    return 4*unit(q+.15*rng.normal(size=q.shape)), bank, labels


def run():
    selected = json.loads((ROOT/"followup.json").read_text())["synthetic"]["selected"]
    rows = []
    for seed in SEEDS:
        q, bank, labels = noisy(seed)
        rows.append(assess(q[256:], bank, labels[256:], selected))
    totals = {m: {k: sum(r[m][k] for r in rows) for k in ("correct", "empty", "kept")}
              for m in selected}
    return dict(seeds=SEEDS, rows=rows, totals=totals)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
