"""Check WSD sensitivity to the rates selected on the short cosine pilot."""
import argparse
import json
from pathlib import Path

from scripts.summarize_kpa_long import (BASE, BUDGETS, GATE, KPA, PARAMS, SEEDS, check, contrast,
                                       describe, validate, validate_run)
from scripts.summarize_kpa_tuned import grid, select


def summarize(originals, records, pilot):
    selection = select(pilot)["rates"]
    rates = {k: selection[k] for k in (KPA, GATE)}
    check(selection[BASE] == .001, "cannot reuse Softmax baseline")
    check(len(originals) == len(records) == len(SEEDS), "incomplete WSD experiment")
    baseline, tuned = [], []
    for i, (o, d, seed) in enumerate(zip(originals, records, SEEDS)):
        ref = validate(o, seed)
        env = dict(o["env"], rates=rates)
        del env["lr"]
        check(d["env"] == env and d["target"] == o["target"], "different data, software or target")
        order = [KPA, GATE] if i % 2 == 0 else [GATE, KPA]
        check([r["idea"] for r in d["runs"]] == order, "incomplete or reordered runs")
        group = {BASE: ref[BASE]}
        for r in d["runs"]:
            k = r["idea"]
            validate_run(r, dict(env, lr=rates[k]), seed, PARAMS[k])
            check(r["shared_sha256"] == ref[k]["shared_sha256"] and "test" not in r,
                  "different initial weights or wrong split")
            if k == GATE:
                check(all(r[name] == ref[k][name] for name in ("gate_sha256", "gate")),
                      "mismatched gate")
            group[k] = r
        baseline.append(ref)
        tuned.append(group)

    def compare(j, split):
        def values(gs, key, metric="loss"):
            return [g[key]["endpoints"][j][split][metric] for g in gs]
        return dict(ppl={m: describe(values(tuned, m, "ppl")) for m in (KPA, GATE, BASE)},
                    selected_minus_common={m: contrast(values(tuned, m), values(baseline, m))
                                           for m in (KPA, GATE)},
                    kpa_minus_control={m: contrast(values(tuned, KPA), values(tuned, m))
                                       for m in (GATE, BASE)})
    return dict(seeds=list(SEEDS), rates=rates, endpoints={
        str(n): {k: compare(j, k) for k in ("hold", "val")} for j, n in enumerate(BUDGETS)})


def load(root, stem):
    return [json.loads((root/f"{stem}{s}.json").read_text()) for s in SEEDS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("research/kpa_long"))
    ap.add_argument("--grid", type=Path, default=Path("research/kpa_tuned"))
    args = ap.parse_args()
    out = summarize(load(args.root, "long"), load(args.root, "rates"), grid(args.grid))
    print(json.dumps(out, indent=2, allow_nan=False))
