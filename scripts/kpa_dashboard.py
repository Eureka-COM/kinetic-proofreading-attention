"""Make a portable comparison chart with only the metrics in the verified reports."""
import argparse
import json
from pathlib import Path


def panels(root):
    def read(folder, name="summary"):
        return json.loads((root/folder/f"{name}.json").read_text())

    kpa, base, gate, cal, full = ("KPA-MATCHED", "BASELINE", "ABL-104-GATE", "GATE-CAL",
                                "KPA-FULL-ROPE")
    names = {kpa: "KPA", base: "標準Softmax", gate: "通常ゲート", cal: "較正ゲート",
             full: "全幅RoPEのKPA",
             "packed": "KPA・FP32融合", "combined": "KPA・最速試作"}
    long = read("kpa_long")
    timed = read("kpa_tuned")
    extra = read("kpa_tuned", "additional")
    rates = read("kpa_long", "rates_summary")
    result = []
    for step in ("2500", "6104", "9766"):
        r = long["endpoints"][step]
        methods = r["methods"]
        selected = rates["endpoints"][step]["hold"]["ppl"]
        rows = []
        for m in (kpa, gate, base):
            rows.append(dict(name=names[m], v=selected[m]["values"],
                             aux=[selected[m]["values"][i]-methods[m]["hold"]["values"][i]
                                  for i in range(3)], kinetic=m == kpa))
        result.append(dict(title={"2500": "4,096万", "6104": "約1億", "9766": "約1.6億"}[step],
                           seeds=long["seeds"], rows=rows, unit="対共通LR",
                           note="方式別の最大LRで学習し、終点ごとに最後の10%で冷却。右端は最大LRを0.001に固定した場合からのPPL変化。負なら改善。"))
    methods = {**timed["methods"], **extra}
    order = [kpa, base, gate, cal, full, *extra]
    rows = [dict(name=names[m], v=methods[m]["hold"]["values"],
                 aux=[x/1e6 for x in methods[m]["tokens"]["values"]], extra=m in extra, kinetic=m in (kpa, full, *extra)) for m in order]
    result.append(dict(title="1,500秒", seeds=timed["seeds"], rows=rows, unit="学習量 M",
                       note="方式ごとに検証でLRを選択。破線より下は本試験後の追加枠。学習量は百万トークン単位。"))
    modes = [("reset", "512分割"), ("plain", "2048連続"), ("window", "直近512"),
             ("first", "先頭＋511"), ("fade", "遠方を減衰")]
    for m in (kpa, gate, base):
        reads = methods[m]["context"]
        rows = [dict(name=name, v=reads[k]["ppl"]["values"],
                     aux=reads[k]["windows_better"]) for k, name in modes]
        result.append(dict(title=names[m], seeds=timed["seeds"], rows=rows, unit="改善窓数",
                           note="1,500秒後の同じ重みで後ろ1,536予測を採点。改善窓数は512分割より良い窓の数（全128窓）。"))
    equal = read("kpa_tuned", "equal")
    sensitivity = read("kpa_tuned", "sensitivity")
    for title, seeds, tuned, common in [
        ("cosine", equal["seeds"], {m: r["hold"] for m, r in equal["methods"].items()},
         sensitivity["hold"]["common_ppl"]),
        ("WSD", long["seeds"], rates["endpoints"]["9766"]["hold"]["ppl"],
         {m: r["hold"] for m, r in long["endpoints"]["9766"]["methods"].items()})
    ]:
        rows = []
        for m in (kpa, gate, base):
            rows.append(dict(name=names[m], v=tuned[m]["values"], aux=[equal["methods"][m]["lr"]]*3,
                             kinetic=m == kpa))
            if m != base:
                rows.append(dict(name=names[m]+"・共通", v=common[m]["values"], aux=[.001]*3, kinetic=m == kpa))
        result.append(dict(title=title, seeds=seeds, rows=rows, unit="最大LR",
                           note="全方式が約1.6億トークンを学習。「共通」は最大LRを0.001に固定。ほかは検証で選択。標準Softmaxは両条件が一致。"))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("research"))
    args = ap.parse_args()
    template = Path(__file__).with_name("kpa_dashboard.html").read_text()
    data = json.dumps(panels(args.root), ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    print(template.replace("/*REPORTS*/[]", data), end="")


if __name__ == "__main__":
    main()
