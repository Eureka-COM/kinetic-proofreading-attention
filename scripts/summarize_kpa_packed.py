"""Audit full-step gradient checks and timings, independent of CUDA."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_budget import check
from scripts.summarize_kpa_dkv import maximum

BASE = dict(variant="reuse", tiles=[32, 32, 64, 16], launch=[4, 1, 4, 1])
JOINT = dict(BASE, tiles=BASE["tiles"]+[32, 16], launch=BASE["launch"]+[2, 1])
CONFIGS = dict(reference=BASE, packed=dict(BASE, direct=True, layout="fp32"),
               native=dict(BASE, direct=True, layout="native"),
               joint=dict(JOINT, direct=True, layout="fp32", joint=True),
               combined=dict(JOINT, direct=True, layout="native", joint=True))


def timings(records, names):
    packed = "packed" in names
    check([r["length"] for r in records] == [512, 2048], "incomplete lengths")
    result = {}
    for entry in records:
        pairs = entry["pairs_ms"]
        check(len(pairs) == 2*len(names) and entry["tokens"] == 16384, "invalid trial size")
        for i, p in enumerate(pairs):
            j = i % len(names)
            seq = names[j:]+names[:j]
            if packed and i >= len(names):
                seq.reverse()
            check(list(p) == seq and all(0 < v < math.inf for v in p.values()), "corrupt timing")
        rows = {}
        for tag in names:
            ms = [p[tag] for p in pairs]
            speed = [p["reference"]/p[tag] for p in pairs]
            rows[tag] = dict(ms=median(ms), speedup=median(speed), wins=sum(x>1 for x in speed))
            if packed:
                peak = entry["peaks"]
                check(len(peak) == len(pairs) and all(p[tag] > 0 for p in peak), "missing peak")
                rows[tag]["peak_mib"] = median(p[tag] for p in peak)/2**20
                for stage in ("initial", "updated"):
                    d = entry[stage][tag]
                    check(0 < d["loss"] < 100 and 0 < d["ref_loss"] < 100 and
                          all(0 <= d[k] < math.inf for k in
                              ("logit_differences", "grad_max_abs", "grad_relative_l2")), "bad gradients")
                    rows[tag][stage] = d
        result[str(entry["length"])] = rows
    return result


def joint_summary(d):
    s, *repeats = d["core"]
    check(s["length"] == 512 and len(s["rows"]) == 11 and s["rows"][0]["cfg"] is None, "missing grid")
    candidates = [r for r in s["rows"][1:] if "rejected" not in r]
    for r in candidates:
        maximum(r["tf32"])
    candidate = min(candidates, key=lambda r: median(r["ms"]))["cfg"]
    check(candidate == d["candidate"], "not fastest joint configuration")
    for record in d["core"]:
        for row in record["rows"]:
            if "rejected" not in row:
                check(len(row["ms"]) == 7 and all(0 < x < math.inf for x in row["ms"]), "timing error")
    check([r["length"] for r in repeats] == [512, 2048, 8192], "missing replication")
    core = {}
    for rep in repeats:
        t = str(rep["length"])
        check([r["cfg"] for r in rep["rows"]] == [None, candidate], "changed configuration")
        ref, joint = [median(r["ms"]) for r in rep["rows"]]
        dq = d["dq"][t]
        check(len(dq["repeat_max"]) == 4 and all(0 <= x < math.inf for x in
              [dq["max_abs"], dq["relative_l2"], *dq["repeat_max"]]), "invalid dQ checks")
        core[t] = dict(reference_ms=ref, joint_ms=joint, speedup=ref/joint, dq=dq)
    check(set(d["direct"]) == {f"{n}_torch.{dt}" for n in (137, 512, 513, 2048)
                                for dt in ("bfloat16", "float32")}, "missing layout errors")
    for metrics in d["direct"].values():
        check(set(metrics) == {"out", "dq", "dk", "dv", "dg0", "dg1"} and
              all(0 <= v["mismatched"] <= v["count"] and 0 <= v["relative_l2"] < math.inf
                  for v in metrics.values()), "invalid direct gradients")
    return dict(candidate=candidate, core=core,
                max_abs={k: maximum(d["parity"][k]) for k in ("ieee", "tf32")},
                e2e=timings(d["e2e"], ["reference", "joint", "fp32", "native"]))


def matches(row):
    return all(row[s]["loss"] == row[s]["ref_loss"] and row[s]["logit_differences"] == 0
               and row[s]["grad_max_abs"] == row[s]["grad_relative_l2"] == 0 for s in ("initial", "updated"))


def packed_summary(d):
    check(d["configs"] == CONFIGS and set(d["projection"]) == {"16_True", "16_False", "64_True", "64_False"},
          "different candidates")
    rows = timings(d["e2e"], list(CONFIGS))
    check(all(matches(v["reference"]) for v in rows.values()), "reference is not reproducible")
    ok = (all(d["projection"][f"{width}_True"] == [0]*4 for width in (16, 64))
          and all(matches(v["packed"]) for v in rows.values()) and rows["512"]["packed"]["speedup"] >= 1.015)
    return dict(e2e=rows, projection=d["projection"], extra_kernel=CONFIGS["packed"] if ok else None)


def summarize(root):
    def get(name):
        return json.loads((root/f"{name}.json").read_text())
    return dict(joint=joint_summary(get("joint")), packed=packed_summary(get("packed")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path("research/kpa_long"))
    ap.add_argument("--extra", action="store_true")
    args = ap.parse_args()
    result = summarize(args.root)
    print(json.dumps(result["packed"]["extra_kernel"] if args.extra else result, indent=2, allow_nan=False))
