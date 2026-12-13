"""Validate the paired study and compute descriptive statistics without CUDA."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

SEEDS = (42, 137, 2026)
KPA = "KPA-MATCHED"
METHODS = (KPA, "BASELINE", "KPA-DOT-FIXED", "ABL-104-GATE")
DOT = ("KPA-DOT", "KPA-DOT-CONST", "KPA-DOT-FIXED", "KPA-DOT-MASS")
PROOF = ("KPA-PROOF", "KPA-PROOF-CONST", "KPA-PROOF-FIXED", KPA)
RATES = (.0006, .001, .0015)
VARIANTS = ("legacy", "first", "prior", "narrow", "short", "wide")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def by_method(rows, methods):
    check(sorted(r["idea"] for r in rows) == sorted(methods), "incomplete or duplicate methods")
    return {r["idea"]: r for r in rows}


def validate_timing(d):
    check(set(d["parity"]) == set(VARIANTS) | {"fixed"}, "incomplete numerical checks")
    for pair in d["parity"].values():
        for p in ("ieee", "tf32"):
            check(set(pair[p]) == {"out", "dq0", "dk0", "dqm", "dkm", "dv", "dg0", "dg1"}
                  and all(math.isfinite(v) and v >= 0 for v in pair[p].values()), "invalid errors")
    for length in ("256", "512", "2048"):
        row = d["tuning"][length]
        check(row["length"] == int(length) and row["tokens"] == (8192 if length == "256" else 16384),
              "incorrect benchmark shape")
        times = row["ms"]
        check(set(times) == set(VARIANTS) and all(len(v) == 5 and min(v) > 0 for v in times.values()),
              "incomplete kernel sweep")
        best = min(VARIANTS, key=lambda k: median(times[k]))
        check(row["winner"] == best, "incorrect kernel winner")
        seq = [("old", "legacy"), ("prior", "prior"), ("new", best)]
        check([(r["label"], r["name"]) for r in row["check"]] == seq + seq[::-1]
              and all(r["ms"] > 0 for r in row["check"]), "incorrect timing order")


def validate(d, seed):
    env = d["env"]
    check(env["seed"] == seed and env["seconds"] == 510 and env["search"] == 32
          and env["factor_steps"] == 500, "wrong seed or budget")
    validate_timing(d)
    factors = by_method(d["factors"], DOT + PROOF)
    final = by_method(d["final"], METHODS)
    search = d["search"]
    check(len(search) == len(RATES)*len(METHODS), "missing validation trials")
    for m in METHODS:
        grid = [r for r in search if r["idea"] == m]
        check(sorted(r["lr"] for r in grid) == list(RATES), "invalid LR grid")
        winner = min(grid, key=lambda r: (r["val"]["loss"], r["lr"]))
        check(final[m]["lr"] == winner["lr"], "incorrect validation selection")
    for group in (d["factors"], d["search"] + d["final"]):
        check(len({r["shared_sha256"] for r in group}) == 1, "unpaired initialization")
    for stage in ("factors", "search", "final"):
        small = stage == "factors"
        for r in d[stage]:
            check(r["seed"] == seed and r["tokens"] == (8192 if small else 16384)*r["steps"]
                  and r["sec"] > 0 and r["steps"] > 0, "incorrect token count or seed")
            if small:
                check(r["lr"] == .0018 and r["steps"] == 500 and not r["nan_steps"], "invalid factors")
            else:
                budget = env["search"] if stage == "search" else env["seconds"]
                check(r["budget"] == budget and budget <= r["sec"] < budget + 2
                      and math.isclose(r["tok_s"]*r["sec"], r["tokens"])
                      and r["history"][-1][0] == r["steps"]
                      and abs(r["history"][-1][1] - r["sec"]) <= .000051, "incorrect wall time")
            check(("test" in r) == (stage != "search"), "unexpected test evaluation")
            for split, n in (("val", 247289), ("test", 283287)):
                if split == "test" and stage == "search":
                    continue
                length = 256 if small else 512
                check(r[split]["tokens"] == (n-1)//length*length
                      and abs(math.log(r[split]["ppl"])-r[split]["loss"]) < .0001,
                      "invalid evaluation")
    return factors, final


def timing(ds):
    result = {}
    for length in ("256", "512", "2048"):
        rows = [d["tuning"][length] for d in ds]
        speeds = {label: [1000*r["tokens"]/median(c["ms"] for c in r["check"] if c["label"] == label)
                          for r in rows] for label in ("old", "prior", "new")}
        result[length] = dict(winners=[r["winner"] for r in rows],
            check_tok_s=speeds, mean_tok_s={k: mean(v) for k, v in speeds.items()},
            ratios={k: [a/b for a, b in zip(speeds["new"], speeds[k])] for k in ("old", "prior")})
    return result


def describe(groups):
    out = {}
    for key in groups[0]:
        rows = [g[key] for g in groups]
        ppl = [r["test"]["ppl"] for r in rows]
        out[key] = dict(test=ppl, mean=mean(ppl), sd=stdev(ppl),
                        val=mean(r["val"]["ppl"] for r in rows),
                        lr=[r["lr"] for r in rows], sec=[r["sec"] for r in rows],
                        tokens=[r["tokens"] for r in rows], tok_s=mean(r["tok_s"] for r in rows))
    return out


def contrast(xs, ys):
    delta = [x-y for x, y in zip(xs, ys)]
    return dict(delta=delta, mean=mean(delta), sd=stdev(delta), wins=sum(x < 0 for x in delta))


def effects(factors):
    def diff(a, b):
        return contrast(factors[a]["test"], factors[b]["test"])
    out = {f"{a} - {b}": diff(a, b) for group in (DOT, PROOF) for a, b in zip(group[1:], group)}
    for a, b in zip(PROOF, DOT):
        out[f"{a} - {b}"] = diff(a, b)
    out["routing × dynamic versus fixed"] = contrast(
        diff(PROOF[-1], DOT[-1])["delta"], diff(PROOF[-2], DOT[-2])["delta"])
    return out


def summarize(root):
    ds = [json.loads((root / f"seed{s}.json").read_text()) for s in SEEDS]
    check(all(d["env"]["sha256"] == ds[0]["env"]["sha256"] for d in ds), "different data")
    groups = [validate(d, s) for d, s in zip(ds, SEEDS)]
    factors = describe([g[0] for g in groups])
    final = describe([g[1] for g in groups])
    return dict(seeds=list(SEEDS), timing=timing(ds), factors=factors, effects=effects(factors),
                final=final, kpa_minus_control={
                    m: contrast(final[KPA]["test"], final[m]["test"]) for m in METHODS[1:]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    print(json.dumps(summarize(ap.parse_args().root), indent=2, allow_nan=False))
