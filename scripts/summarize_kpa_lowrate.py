"""Check the low-LR rerun of KPA, calibrated gates and zero-bias gates."""
import argparse
import json
from pathlib import Path

from scripts import summarize_kpa_bias as study
from scripts.summarize_kpa_triad import budget, nll
from scripts.summarize_kpa_tuned import check, describe

ARMS = ("kinetic", "calibrated", "zero_low")
ORDERS = ("012", "021", "102", "120", "201", "210")


def validate(data, main, seed):
    group = study.validate(main, seed)
    env, rows = data["env"], data["runs"]
    study.validate_env(env, seed, lower=True)
    check(all(env[k] == main["env"][k] for k in ("torch", "cuda", "triton", "long_starts")),
          "setup differs from the first round")
    expected = [ARMS[int(i)] for i in ORDERS[study.SEEDS.index(seed)]]
    check([r["mode"] for r in rows] == expected, "missing or reordered low-rate runs")
    for mode, r in zip(expected, rows):
        study.validate_row(r, env, mode, lower=True)
        ref = group[mode]
        for k in ("model_sha256", "common_sha256", "shared_sha256", "gate_sha256", "branch_rng", "rng"):
            check(r[k] == ref[k], "different initialization or training starts "+k)
        check(r["equal"]["rng"] == ref["equal"]["rng"], "different branch")
        if mode == "calibrated":
            check(r["calibration"]["starts"] == ref["calibration"]["starts"], "calibration starts")
    return {r["mode"]: r for r in rows}


def summarize(records, first):
    check(len(records) == len(first) == 6, "missing record")
    groups = [validate(d, m, s) for d, m, s in zip(records, first, study.SEEDS)]
    previous = [{r["mode"]: r for r in d["runs"]} for d in first]
    methods, changes, pairs = {}, {}, {}
    for m in ARMS:
        rows = [g[m] for g in groups]
        methods[m] = dict(long=budget(rows), short=budget([r["equal"] for r in rows]),
                          extra=budget([dict(holds=r["extra"]) for r in rows[3:]]),
                          tok_s=describe([r["tok_s"] for r in rows]))
        prev = [g[m] for g in previous]
        changes[m] = {k: study.paired(methods[m][k]["nll"]["values"], values) for k, values in (
            ("short", [nll(r["equal"]) for r in prev]), ("long", [nll(r) for r in prev]),
            ("extra", [nll(r, "extra") for r in prev[3:]]))}
    for a, b in (("kinetic", "zero_low"), ("calibrated", "zero_low"), ("kinetic", "calibrated")):
        p = {k: study.paired(methods[a][k]["nll"]["values"], methods[b][k]["nll"]["values"])
             for k in ("short", "long", "extra")}
        p["speed"] = describe([g[a]["tok_s"]/g[b]["tok_s"] for g in groups])
        v = p["long"]
        p["lead"] = (a if v["mean"] <= -.01 and v["wins"] >= 5 else b
                     if v["mean"] >= .01 and sum(x > 0 for x in v["delta"]) >= 5 else None)
        pairs[a+"-"+b] = p
    return dict(seeds=list(study.SEEDS), methods=methods, pairs=pairs, low_minus_first=changes)


def load(root=study.ROOT):
    return ([json.loads((root/f"low{s}.json").read_text()) for s in study.SEEDS], study.load(root)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=study.ROOT)
    print(json.dumps(summarize(*load(parser.parse_args().root)), indent=2, allow_nan=False))
