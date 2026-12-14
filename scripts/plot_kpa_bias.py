"""Self-contained, paired-seed learning-rate and gate comparison."""
import json

from scripts.summarize_kpa_bias import ROOT, load, summarize
from scripts import summarize_kpa_lowrate as low


def table(result):
    rows = {k: {**{tag: v[tag]["ppl"]["values"] for tag in ("short", "long", "extra")},
                "rate": v["tok_s"]["values"]} for k, v in result["methods"].items()}
    return rows


def render(result, second):
    data = dict(seeds=result["seeds"], full=table(result), low=table(second))
    return HTML.replace("/*data*/", json.dumps(data, allow_nan=False))


HTML = """<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>KPA と局所ゲートの初期値・学習率比較</title>
<style>
:root{color-scheme:light dark;--edge:var(--border,#8b959d54);--ink:var(--foreground,CanvasText);
--soft:var(--muted,#8198a71f);--ref:var(--chart-1,#246ccb);--new:var(--chart-2,#198376);--rate:var(--chart-3,#ce7122)}
body{margin:0 auto;max-width:820px;color:var(--ink);font:13px/1.5 var(--font-sans,system-ui);
font-variant-numeric:tabular-nums}
nav,header{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
button,select{font:inherit;color:inherit;border:1px solid var(--edge);padding:6px 9px;border-radius:6px;background:transparent}
button{cursor:pointer}button[aria-pressed=true]{font-weight:650;border-color:var(--ref);background:var(--secondary,#8797ad25)}
select{margin-left:auto}#phase{margin:0}option{color:var(--ink);background:var(--card,Canvas)}
header{margin:15px 0 6px;font-weight:650}header select{margin-left:0;font-size:12px;font-weight:400}
.r{display:grid;grid-template-columns:124px 55px 1fr 53px 60px;gap:9px;align-items:center;min-height:39px;border-bottom:1px solid var(--edge);text-align:right}
.r span:first-child{text-align:left}.minor{font-size:12px;opacity:.83;min-height:29px}
.track{position:relative;height:11px;border-radius:2px;background:var(--soft)}
.track i{display:block;height:11px;position:absolute;border-radius:2px;background:var(--new)}
.track em{position:absolute;top:-4px;height:19px;border-left:1px dashed var(--ink);opacity:.8}
p{margin:8px 0 0;line-height:1.65;font-size:12px;opacity:.85}
#paired .r{grid-template-columns:104px 1fr 66px}#paired .r span:nth-child(2){text-align:center}
@media(max-width:520px){body{font-size:12px}.r{grid-template-columns:93px 42px 1fr 41px 48px;gap:5px}
.minor,button,select,header select{font-size:10px}button,select{padding:5px 4px}nav{gap:4px}#paired .r{grid-template-columns:74px 1fr 52px}}
</style>
<nav><select id="phase" aria-label="試験"><option value="full">6条件</option><option value="low" selected>低学習率の再試験</option></select><button data-v="short">1,049万</button><button data-v="long">4,096万</button><button data-v="extra">追加区間</button>
<select id="seed" aria-label="初期値"></select></nav>
<div id="results" aria-live="polite"></div>
<header><select id="left" aria-label="比較する方式"></select>−<select id="right" aria-label="比較基準"></select></header>
<div id="paired"></div><p id="note"></p>
<script>
const {seeds,full,low}=/*data*/;let rows=full;
const labels={kinetic:"局所KPA",calibrated:"ヘッド別校正",shared:"共通 −1.52",zero:"ゲート 初期値0",shared_low:"共通 −1.52",zero_low:"ゲート 初期値0"};
const get=id=>document.getElementById(id),left=get("left"),right=get("right"),seed=get("seed");
const rate=k=>rows===low||k.endsWith("_low")?"0.0006":"0.001";
let tag="long";
function phase(){
 rows=get("phase").value==="full"?full:low;
 for(const menu of [left,right]){
   menu.replaceChildren();
   for(const m of Object.keys(rows))menu.add(new Option(labels[m]+" / "+rate(m),m));
 }
 left.value=rows===low?"kinetic":"shared_low";right.value="zero_low";change(tag);
}
function render(){
 const from=tag==="extra"?3:0,N=6-from,idx=Number(seed.value);
 const avg=a=>idx<0?a.reduce((v,u)=>v+u,0)/a.length:a[idx];
 const arr=k=>rows[k][tag],keys=Object.keys(rows).sort((a,b)=>avg(arr(a))-avg(arr(b)));
 const max=Math.max(...keys.map(k=>avg(arr(k))))*1.02;
 let out='<div class="r minor"><span>局所6層の方式</span><span>学習率</span><span>短いほど良い</span><span>PPL ↓</span><span>千tok/s ↑</span></div>';
 for(const k of keys){
   const x=avg(arr(k)),color=k==="kinetic"?"ref":k.endsWith("_low")?"rate":"new";
   out+='<div class="r"><span>'+labels[k]+'</span><span>'+rate(k)+'</span><div class="track"><i style="background:var(--'+color+');width:'+100*x/max+'%"></i></div><b>'+x.toFixed(2)+'</b><span>'+(avg(rows[k].rate.slice(from))/1000).toFixed(1)+'</span></div>';
 }
 get("results").innerHTML=out;
 const diff=arr(left.value).map((x,i)=>Math.log(x/arr(right.value)[i])),range=Math.max(.01,...diff.map(Math.abs));
 const fmt=x=>(x>0?"+":"")+x.toFixed(4);
 let s='<div class="r minor"><span>保留NLL差</span><span>← 左が優位　｜　右が優位 →</span><span>nat/token</span></div>';
 for(let i=0;i<N;i++){
   const x=diff[i],w=x/range*48;
   s+='<div class="r" style="font-weight:'+(idx===i?700:400)+'"><span>'+seeds[from+i]+(from+i<3?" 再":" 新")+'</span><div class="track"><i style="left:'+(50+Math.min(0,w))+'%;width:'+Math.abs(w)+'%;background:var(--'+(x<0?'ref':'new')+')"></i><em style="left:50%"></em></div><span>'+fmt(x)+'</span></div>';
 }
 get("paired").innerHTML=s;
 get("note").textContent=N+"組の平均差 "+fmt(diff.reduce((a,b)=>a+b,0)/N)+" nat/token。左の勝ち数 "+diff.filter(x=>x<0).length+"/"+N+"。"+
 (tag==="extra"?"追加区間は新規3組だけを4,096万トークン時点で評価。":"再は前回と同じ初期値、新は今回追加した初期値。")+
 "速度は4,096万トークンの本線で計測。初期値0と−1.52は学習開始後にヘッド別に変化する。";
}
function change(t){
 tag=t;document.querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.v===t));
 const ids=seeds.slice(t==="extra"?3:0);
 seed.replaceChildren(new Option(ids.length+"組平均","-1"));ids.forEach((x,i)=>seed.add(new Option("seed "+x,i)));render();
}
document.querySelectorAll("button").forEach(b=>b.onclick=()=>change(b.dataset.v));
seed.onchange=left.onchange=right.onchange=render;get("phase").onchange=phase;phase();
</script></html>
"""


if __name__ == "__main__":
    (ROOT/"comparison.html").write_text(render(summarize(*load()), low.summarize(*low.load())))
