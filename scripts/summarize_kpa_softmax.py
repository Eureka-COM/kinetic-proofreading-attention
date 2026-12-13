"""Audit the long-horizon SDPA LR control and cross-rate contrasts."""
import argparse
import json
from pathlib import Path

from scripts.summarize_kpa_equal import (BASE, FINAL, GATE, KPA, check, contrast, describe, equal,
                                         grid, score, summarize as verify, wall)


def compare(root):
    original, common, low = (equal(root, stem) for stem in ("equal", "common", "soft"))
    verify(grid(root), wall(root), json.loads((root/"kernel.json").read_text()), original, common)
    groups = []
    for seed, a, b, c in zip(FINAL, original, common, low):
        ref = {r["idea"]: r for r in a["runs"]}
        repeated = {r["idea"]: r for r in b["runs"]}
        check(c["env"] == dict(a["env"], rates={BASE:.0006}) and len(c["runs"]) == 1, "wrong experiment")
        extra = c["runs"][0]
        check(extra["lr"] == .0006 and extra["seed"] == seed and 0 < extra["sec"] < float("inf")
              and "test" not in extra and all(extra[k] == ref[BASE][k] for k in
                  ("idea","params","shared_sha256","steps","tokens","rng_end")), "unpaired SDPA control")
        score(extra["hold"], 262144)
        score(extra["val"], 246784)
        groups.append(dict(soft_low=extra, soft=ref[BASE], gate=ref[GATE],
                           kpa=ref[KPA], kpa_common=repeated[KPA], gate_common=repeated[GATE]))

    result = {}
    for split in ("hold", "val"):
        losses = {m:[g[m][split]["loss"] for g in groups] for m in groups[0]}
        result[split] = dict(ppl={m:describe([g[m][split]["ppl"] for g in groups]) for m in losses},
                             contrasts={f"{a} - {b}": contrast(losses[a], losses[b]) for a,b in [
                                 ("soft_low","soft"), ("kpa_common","gate"), ("kpa_common","soft_low"),
                                 ("kpa","soft_low"), ("gate","soft_low"), ("gate_common","soft_low")]})
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path("research/kpa_tuned"))
    print(json.dumps(compare(ap.parse_args().root), indent=2, allow_nan=False))
