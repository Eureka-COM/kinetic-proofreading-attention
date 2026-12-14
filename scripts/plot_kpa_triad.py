"""Build the offline report using only validated results."""
import json
from pathlib import Path

from scripts import summarize_kpa_triad as main, summarize_kpa_disjoint as control
from scripts import summarize_kpa_triad_long as extension


def render(root):
    raw = main.load(root)
    trial = main.summarize(raw)
    other = control.summarize(control.load(root), raw)
    longer = extension.summarize(extension.load(root))

    def table(data, field=None):
        return dict(seeds=data["seeds"], rows={
            m: [(r[field] if field else r)["ppl"]["values"], r["tok_s"]["values"]]
            for m, r in data["methods"].items()})

    views = [table(trial, "timed"), table(trial, "equal"), table(other),
             table(longer, "short"), table(longer, "long")]
    return HTML.replace("/*records*/", json.dumps(views, allow_nan=False))


HTML = """<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KPA 125M · 学習量と時間を揃えた比較</title>
<style>
:root{color-scheme:light dark;--ink:var(--foreground,CanvasText);--line:var(--border,#8096a844);
--soft:var(--muted,#8198a71f);--main:var(--chart-1,#148e87);--ref:var(--chart-2,#b07c30)}
body{margin:0 auto;max-width:840px;font:13px/1.5 var(--font-sans,system-ui);color:var(--ink);font-variant-numeric:tabular-nums}
nav,header{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
header{margin:14px 0 5px;justify-content:space-between;font-weight:650}
button,select{font:inherit;color:inherit;background:transparent;border:1px solid var(--line);border-radius:6px;padding:6px 9px}
option{background:var(--card,Canvas);color:var(--ink)}
button{cursor:pointer}button[aria-pressed=true]{background:var(--secondary,#8198a72b);border-color:var(--main);font-weight:650}
select{font-size:12px;font-weight:400}
.row{display:grid;grid-template-columns:125px 1fr 57px 74px 60px;align-items:center;gap:10px;
text-align:right;min-height:41px;border-bottom:1px solid var(--line)}
.row span:first-child{text-align:left}.head{font-size:12px;opacity:.78;min-height:33px}
.bar{height:11px;background:var(--soft);border-radius:2px;position:relative}
.bar i{display:block;height:11px;border-radius:2px;background:var(--main)}
.bar em{position:absolute;top:-4px;bottom:-4px;border-left:1px dashed var(--ink);opacity:.75}
.other i{background:var(--ref);opacity:.65}
.kpa{font-weight:700}.guide{text-align:center}
p{font-size:12px;line-height:1.7;margin:11px 0 0;opacity:.85}
@media(max-width:525px){.guide{visibility:hidden;font-size:0}body{font-size:12px}.row{grid-template-columns:94px 1fr 46px 51px 43px;gap:5px}.head{font-size:10px}
button{font-size:11px;padding:5px 6px}nav{gap:4px}header{font-size:12px}}
</style>
<nav aria-label="比較を選択"><button>同じ180秒</button><button>同じ学習量</button><button>配分の検証</button>
<button>倍率調整・短期</button><button>倍率調整・長期</button></nav>
<header><span id="budget"></span><select aria-label="学習の初期値"></select></header>
<section aria-live="polite" id="chart"></section><p id="note"></p>
<script>
const data=/*records*/, labels={base:"標準Softmax",gate:"全域ゲート",hybrid:"線形9＋全域3",
local:"局所Softmax",gated:"局所ゲート",kinetic:"局所KPA",mass:"行和＋Softmax",calibrated:"倍率調整ゲート"};
const names=["180秒","1,049万トークン","1,049万トークン","1,049万トークン","4,096万トークン"];
const buttons=Array.from(document.querySelectorAll("button")),menu=document.querySelector("select");
let view=0;
function draw(){
 const group=data[view],idx=Number(menu.value),rows=group.rows;
 const avg=a=>idx<0?a.reduce((x,y)=>x+y,0)/a.length:a[idx];
 const reference=view<2?"base":"gated",ref=rows[reference],line=avg(ref[0]);
 const scale=Math.max(...Object.values(rows).map(x=>avg(x[0])))*1.03;
 document.getElementById("budget").textContent="系列長 8,192  ·  "+names[view]+"  ·  保留PPL";
 let s='<div class="row head"><span>学習方式</span><span>短いほど良い</span><span>PPL ↓</span><span>千tok/s ↑</span><span>速度比</span></div>';
 for(const [key,[ppl,rate]] of Object.entries(rows).sort((a,b)=>avg(a[1][0])-avg(b[1][0]))){
   let x=avg(ppl),ratio=avg(rate.map((v,i)=>v/ref[1][i]));
   s+='<div class="row '+(key==="kinetic"?"kpa":"other")+'"><span>'+labels[key]+'</span>'+
    '<div class="bar"><i style="width:'+100*x/scale+'%"></i><em style="left:'+100*line/scale+'%"></em></div>'+
    '<span>'+x.toFixed(2)+'</span><span>'+(avg(rate)/1000).toFixed(1)+'</span><span>'+ratio.toFixed(2)+'×</span></div>';
 }
 if(view>=3){
   s+='<div class="head row"><span>各seedのPPL</span><span class="guide">← KPA優位　｜　倍率調整優位 →</span><span>局所KPA</span><span>倍率調整</span><span>差</span></div>';
   const spread=Math.max(...rows.kinetic[0].map((v,i)=>Math.abs(v-rows.calibrated[0][i])),.01);
   group.seeds.forEach((n,i)=>{
     const x=rows.kinetic[0][i],y=rows.calibrated[0][i],gap=x-y;
     s+='<div class="row"><span>seed '+n+'</span><div class="bar '+(gap>0?'other':'')+'"><em style="left:50%"></em>'+
        '<i style="position:absolute;left:'+(50+Math.min(0,gap)*48/spread)+'%;width:'+Math.abs(gap)*48/spread+'%"></i></div><span>'+x.toFixed(2)+'</span><span>'+y.toFixed(2)+'</span><span>'+(gap>0?"+":"")+gap.toFixed(2)+'</span></div>';
   });
 }
 document.getElementById("chart").innerHTML=s;
 document.getElementById("note").textContent="破線と速度比の基準は"+labels[reference]+"。速度比は同じGPUで比べてから平均。"+
  (view<2?"局所KPAは12層のうち6層。局所Softmaxと局所ゲートは重複するブロックを計算。":
   view===2?"行和＋SoftmaxはKPAの出力倍率を残し、値の配分を局所Softmaxに変えて再学習。局所ゲートは重複計算を省いた版。":
   "別の3 seedで測定。局所ゲートは重複計算を省いた版。倍率調整は局所6層、72ヘッドの初期平均をKPAに合わせた。")+
  ([1,3].includes(view)?" 短期分岐の速度欄には同じ試行の本線速度を表示。":"");
}
function change(i){
 const prev=menu.options[menu.selectedIndex]?.text;
 view=i;buttons.forEach((b,j)=>b.setAttribute("aria-pressed",i===j));
 const seeds=data[i].seeds;
 menu.replaceChildren(new Option(seeds.length+" seed 平均","-1"));
 seeds.forEach((v,k)=>menu.add(new Option("seed "+v,k)));
 menu.selectedIndex=Math.max(0,Array.from(menu.options).findIndex(o=>o.text===prev));draw();
}
buttons.forEach((b,i)=>b.onclick=()=>change(i));menu.onchange=draw;change(4);
</script></html>
"""


if __name__ == "__main__":
    root = Path("research/kpa_triad")
    (root/"comparison.html").write_text(render(root))
