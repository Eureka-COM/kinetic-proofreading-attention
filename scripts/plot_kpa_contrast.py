"""Self-contained explorer of the controlled comparisons and transfer check."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_contrast"


def render():
    results = json.loads((ROOT/"results.json").read_text())
    digits = json.loads((ROOT/"digits.json").read_text())
    modes = []
    for label, match in [
        ("特徴が揃う", (.65, 0, .25, False)),
        ("特徴を混ぜる", (.65, 0, .25, True)),
        ("不一致が小さい", (.30, 0, .25, False)),
        ("一様な差", (0, -.10, .25, False)),
    ]:
        row, = [r for r in results["rows"]
                if tuple(r[k] for k in ("contrast", "shift", "noise", "rotated")) == match]
        modes.append([label, {m: v["preference"] for m, v in row["summary"].items()}])
    for name, mode in [("手書き数字", "native"), ("数字・調整後", "selected")]:
        modes.append([name, {m: v[mode]["correct"]/digits["queries"]
                             for m, v in digits["results"].items()}])
    return PAGE.replace("/*DATA*/", json.dumps(modes, ensure_ascii=False))


PAGE = """<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>多段照合が効く条件</title>
<style>
:root{color-scheme:light dark}
body{margin:0;color:var(--foreground,CanvasText);font:13px/1.6 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
nav{display:flex;gap:5px;flex-wrap:wrap}
button{font:inherit;font-size:12px;color:inherit;background:transparent;border:1px solid var(--border,#8895a64a);border-radius:6px;padding:5px 7px;cursor:pointer}
button[aria-pressed=true]{background:var(--secondary,#8495ac22);border-color:var(--chart-1,#117c84);font-weight:600}
h3{font-size:14px;margin:15px 0 5px}
.row{display:grid;grid-template-columns:140px 1fr 65px;align-items:center;gap:8px;height:36px}
.track{height:12px;background:var(--muted,#8598ac1e);border-radius:2px}
.fill{height:100%;border-radius:2px}
output{text-align:right}
p{font-size:12px;margin:9px 0 0;opacity:.86}
@media(max-width:480px){.row{grid-template-columns:108px 1fr 58px;gap:4px;font-size:12px}}
</style>
<nav></nav><section aria-live="polite"><h3></h3><div id="rows"></div><p></p></section>
<script>
const modes=/*DATA*/;
const notes=[
"2項目の一致度が 0.25 と 0.25 の候補を、0.90 と −0.40 の候補と比較。残り2項目は同じにし、各キーにノイズを加えた。",
"同じ入力を直交回転し、項目の境界を混ぜた。全体の内積と距離は保たれる。",
"比較相手の一致度を 0.55 と −0.05 に変更。合計は同じでも、KPAの差は縮まる。",
"比較相手の一致度が 0.15 と 0.15 の場合。一方の特徴がもう一方を補う構造はない。",
"手書き数字を4区画に分け、899件のラベルを重み付きで集計。初期設定のまま598件を10分類した。",
"方式ごとに別の300件で重みの集中度を8候補から選び、同じ598件を10分類した。"
];
const labels={dot:"内積Softmax",kpa:"KPA",no_distance:"KPA・距離項なし",minimum:"最小一致Softmax"};
function draw(i){
 document.querySelectorAll("button").forEach((b,j)=>b.setAttribute("aria-pressed",i===j));
 document.querySelector("h3").textContent=i<4?"指定した候補の重みが大きかった割合":"手書き数字の正答率";
 document.querySelector("#rows").innerHTML=Object.entries(labels).map(([m,label],j)=>{
  let p=100*modes[i][1][m];
  return '<div class="row"><span>'+label+'</span><div class="track"><div class="fill" style="width:'+p+'%;background:var(--chart-'+(j+1)+',#117c84)"></div></div><output>'+p.toFixed(2)+'%</output></div>';
 }).join("");
 document.querySelector("p").textContent=notes[i]+(i<4?" 12 seed × 256組、同点は0.5件。":"");
}
modes.forEach(([name],i)=>{let b=document.createElement("button");b.textContent=name;b.onclick=()=>draw(i);document.querySelector("nav").append(b)});draw(0)
</script></html>
"""


if __name__ == "__main__":
    (ROOT/"comparison.html").write_text(render())
