"""Build a self-contained view of the timed replication and its held-out spans."""
import json
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_balanced import BASE, GATE, HIGH, LOW, SEEDS, load, summarize


def panel(root, batch32):
    folder = root/"kpa_balanced"
    records = load(folder, "batch" if batch32 else "balanced")
    result = summarize(records, json.loads((root/"kpa_joint_precision/precision.json").read_text()), batch32)
    name = "batch_summary.json" if batch32 else "summary.json"
    if result != json.loads((folder/name).read_text()):
        raise ValueError("stale balanced results")
    rows = []
    for name, tag in [("KPA 0.001", LOW), ("KPA 0.0015", HIGH), ("標準Softmax", BASE), ("通常ゲート", GATE)]:
        if tag not in result["methods"]:
            continue
        m = result["methods"][tag]
        spans = [[x["loss"] for x in next(r["holds"] for r in d["runs"] if r["tag"] == tag)] for d in records]
        scores = m["hold"]["values"]
        speeds = [v/1000 for v in m["tok_s"]["values"]]
        rows.append(dict(name=name, scores=[mean(scores), *scores], speeds=[mean(speeds), *speeds],
                         spans=[[mean(c) for c in zip(*spans)], *spans]))
    return rows


def chart(root=Path("research")):
    template = Path(__file__).with_name("kpa_balanced_chart.html").read_text()
    payload = json.dumps(dict(small=panel(root, False), large=panel(root, True), seeds=SEEDS), ensure_ascii=False, allow_nan=False)
    return template.replace("/*RESULTS*/null", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    print(chart(), end="")
