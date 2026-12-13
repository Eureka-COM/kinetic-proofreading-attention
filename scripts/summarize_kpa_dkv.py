"""Recompute kernel screening, timing and adoption decisions without Triton."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.summarize_kpa_budget import check

BASE = dict(variant="reuse", tiles=[32, 32, 64, 16, 64, 16], launch=[4, 1, 4, 1, 4, 1])
KEYS = {"out", "dq0", "dk0", "dqm", "dkm", "dv", "dg0", "dg1"}


def maximum(x, keys=KEYS):
    check(set(x) == keys and all(0 <= v < math.inf for v in x.values()), "missing error values")
    return max(x.values())


def expected_configs():
    for name in ("reuse", "key_major", "reduce", "key_reduce"):
        for q, k in ((64, 16), (32, 16), (16, 16), (16, 32), (32, 32)):
            for w in (4, 2, 8):
                yield dict(variant=name, tiles=[32, 32, 64, 16, q, k], launch=[4, 1, 4, 1, w, 1])


def screen(d):
    rows = d["screen"]
    check([r["cfg"] for r in rows] == list(expected_configs()), "incomplete candidate grid")
    valid = [r for r in rows if "rejected" not in r]
    for r in valid:
        check(len(r["ms"]) == 9 and all(0 < x < math.inf for x in r["ms"]), "invalid screen")
        maximum(r["tf32"])
    check(valid[0]["cfg"] == BASE, "invalid reference")
    best = min(valid[1:], key=lambda r: median(r["ms"]))
    check(d["configs"] == dict(reference=BASE, candidate=best["cfg"]), "incorrect candidate")
    result = dict(accepted=len(valid))
    for key, r in (("reference", valid[0]), ("candidate", best)):
        result[key] = dict(ms=median(r["ms"]), resources=r["resources"], cfg=r["cfg"])
        result[key]["max_abs"] = {p: maximum(d[key][p]) for p in ("tf32", "ieee")}
        result[key]["near"] = {p: d[key]["near_"+p] for p in ("tf32", "ieee")}
    result["speedup"] = result["reference"]["ms"]/result["candidate"]["ms"]
    return result


def compare(d, replication):
    tags = ["reference", "candidate"] + (["direct"] if replication else [])
    check("RTX 5090" in d["gpu"], "wrong GPU")
    check([r["length"] for r in d["e2e"]] == [512, 2048], "invalid lengths")
    results = {}
    for entry in d["e2e"]:
        pairs = entry["pairs_ms"]
        n = 9 if replication else 8
        check(entry["tokens"] == 16384 and len(pairs) == n, "wrong timing budget")
        for i, row in enumerate(pairs):
            order = (tags[i % 3:]+tags[:i % 3] if replication else tags[::-1] if i % 2 else tags)
            check(list(row) == order and all(0 < x < math.inf for x in row.values()), "wrong timing order")
        summary = dict(ms={k: median(r[k] for r in pairs) for k in tags})
        if replication:
            peak = entry["peak_bytes"]
            check(all(len(peak[k]) == n and min(peak[k]) > 0 for k in tags), "invalid memory")
            summary["peak_mib"] = {k: median(peak[k])/2**20 for k in tags}
        for i, tag in enumerate(tags):
            for source in tags[:i]:
                ratios = [r[source]/r[tag] for r in pairs]
                summary[f"{tag}_vs_{source}"] = dict(speedup=median(ratios), wins=sum(x>1 for x in ratios),
                                                       n=n, min=min(ratios), max=max(ratios))
        results[str(entry["length"])] = summary
    return results


def summarize(d, h):
    chosen = screen(d)
    check(h["configs"] == dict(d["configs"], direct=dict(d["configs"]["candidate"], direct=True)),
          "wrong replication configuration")
    original, replicate = compare(d, False), compare(h, True)
    errors = {p: maximum(h["parity"][p]) for p in ("ieee", "tf32")}
    direct = h["direct"]
    check(set(direct) == {f"{p}_torch.{dtype}" for p in errors for dtype in ("float32", "bfloat16")},
          "missing direct parity")
    for row in direct.values():
        if "failed" not in row:
            maximum(row, {"out", "dq", "dk", "dv", "dg0", "dg1"})
    use_dkv = all(r["512"]["candidate_vs_reference"]["speedup"] >= 1.015 for r in (original, replicate))
    use_direct = (use_dkv and not any("failed" in row for row in direct.values())
                  and replicate["512"]["direct_vs_candidate"]["speedup"] >= 1.005)
    kernel = dict(d["configs"]["candidate"] if use_dkv else BASE, direct=use_direct)
    return dict(screen=chosen, first=original, second=replicate, parity513=errors,
                direct_errors=direct, kernel=kernel)


def load(root):
    return [json.loads((root/f"{name}.json").read_text()) for name in ("dkv", "heads")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", type=Path, default=Path("research/kpa_long"))
    ap.add_argument("--kernel", action="store_true")
    args = ap.parse_args()
    result = summarize(*load(args.root))
    print(json.dumps(result["kernel"] if args.kernel else result, indent=2, allow_nan=False))
