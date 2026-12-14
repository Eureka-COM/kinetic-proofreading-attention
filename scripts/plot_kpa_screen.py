"""Build a standalone view from measured output counts and kernel timings."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_screen"
LABELS = {"dot": "内積Softmax", "kpa": "元のKPA", "screen_kpa": "除外＋KPA",
          "screen_power": "除外＋KPA・べき乗", "screen_dot": "除外＋Softmax", "screen_min": "除外＋最小一致"}


def render():
    def read(name):
        return json.loads((ROOT/(name+".json")).read_text())

    follow, bench = read("followup"), read("bench")["results"]
    data = []
    for key, label in (("noise", "合成・不一致あり"), ("ordinary", "合成・一様な差"),
                       ("quadrants_new", "数字・4分割"), ("haar_new", "数字・Haar"),
                       ("quadrants_official", "公式・4分割"), ("haar_official", "公式・Haar")):
        if key in ("noise", "ordinary"):
            result = read("noise")["totals"] if key == "noise" else follow["synthetic"][key]["totals"]
            count = 9216
        else:
            layout, split = key.split("_")
            result = follow[layout][split]
            count = bench[key]["count"]
        rows = [(title, result[m]["correct"], bench[key]["methods"][m]["median"],
                 result[m]["kept"]/(count*2048)) for m, title in LABELS.items()]
        data.append([label, count, rows])
    return PAGE.replace("/*DATA*/", json.dumps(data, ensure_ascii=False))


PAGE = """<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>2,048件の注意計算での速度と正答率</title>
<style>
:root{color-scheme:light dark}
body{margin:0 auto;color:var(--foreground,CanvasText);font:13px/1.55 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
nav{display:flex;gap:5px;flex-wrap:wrap}
button{border:1px solid var(--border,#90909055);background:transparent;color:inherit;border-radius:6px;font:inherit;font-size:12px;padding:5px 7px;cursor:pointer}
button[aria-pressed=true]{border-color:var(--chart-1,#117c84);font-weight:600;background:var(--secondary,#8495ac22)}
.row,.labels{display:grid;grid-template-columns:154px 1fr 1fr;align-items:center;gap:16px}
.row{min-height:43px;border-bottom:1px solid var(--border,#90909033)}
.labels{font-size:12px;font-weight:600;margin-top:14px}
.cell{display:grid;grid-template-columns:1fr 61px;gap:6px;text-align:right;align-items:center}
.track{background:var(--muted,#90909020);height:9px;border-radius:2px}
.bar{height:100%;border-radius:2px}
p{font-size:12px;opacity:.88;margin:9px 0 0}
@media(max-width:550px){.row,.labels{grid-template-columns:112px 1fr 1fr;gap:7px;font-size:11px}.cell{display:flex;flex-direction:column-reverse;align-items:stretch;gap:3px}.track{height:5px}button{font-size:11px}}
</style>
<nav></nav>
<div class="labels"><span>方式</span><span>正答率 ↑</span><span>時間 ↓ (µs)</span></div>
<section aria-live="polite"><div id="rows"></div><p id="msg"></p></section>
<script>
const data=/*DATA*/;
const cell=(fraction,label,color)=>'<div class="cell"><div class="track"><div class="bar" style="width:'+fraction*100+'%;background:'+color+'"></div></div><span>'+label+'</span></div>';
function show(i){
 document.querySelectorAll("button").forEach((b,j)=>b.setAttribute("aria-pressed",i===j));
 const [name,n,rows]=data[i];
 document.getElementById("rows").innerHTML=rows.map(([m,h,t])=>'<div class="row"><span>'+m+'</span>'+cell(h/n,(100*h/n).toFixed(2)+'%','var(--chart-1,#117c84)')+cell(t/60,t.toFixed(2),'var(--chart-2,#ce8731)')+'</div>').join("");
 const note=i===0?"一部の強い一致が別の不一致を埋め合わせる合成例。問い合わせにノイズを追加。":i===1?"比較相手が3項目とも少しずつ劣る対照。":"UCI手書き数字の10分類。4分割は左上、Haarは画像全体の粗い特徴で最初に候補を絞る。";
 document.getElementById("msg").textContent=note+" 正答率は"+n.toLocaleString("ja-JP")+"件。除外＋KPA・べき乗で残る候補は平均"+(100*rows[3][3]).toFixed(2)+"%。時間はCPU 1スレッドで1問い合わせあたり、11回の中央値。"+(i<2?"合成の時間は最初の1 seedのみ。":"");
}
data.forEach(([name],i)=>{let b=document.createElement("button");b.textContent=name;b.onclick=()=>show(i);document.querySelector("nav").append(b)});show(0);
</script></html>
"""


if __name__ == "__main__":
    (ROOT/"comparison.html").write_text(render())
