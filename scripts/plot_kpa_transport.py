"""Generate a standalone interactive report from validated archives."""
import json
from pathlib import Path

from scripts.summarize_kpa_context import load as context
from scripts.summarize_kpa_transport import load as pilot


def render(root):
    s, c = pilot(root), context(root)
    data = {"seeds": s["seeds"]}
    for name, results in (("short", s), ("long", c)):
        data[name] = {m: [r["speed_vs_base"]["values"], r["hold_ppl"]["values"], r["tok_s"]["values"]]
                      for m, r in results["methods"].items()}
    data["core"] = [[r["t"], r["median"]["base"], r["median"]["linear"]]
                    for r in json.loads((root/"fla.json").read_text())["rows"]]
    data["local"] = [[r["t"], r["median"]["base"], r["median"]["64"]]
                     for r in json.loads((root/"adjacent.json").read_text())["rows"]]
    return HTML.replace("/*ARCHIVE*/", json.dumps(data, allow_nan=False))


HTML = """<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KPA 125M • 学習速度と保留PPL</title>
<style>
:root{color-scheme:light dark;font-family:var(--font-sans,system-ui);font-variant-numeric:tabular-nums;
--line:var(--border,#8995a655);--f:var(--foreground,CanvasText);--weak:var(--muted-foreground,#858a91);
--bar:var(--chart-1,#138a89);--other:var(--chart-2,#b67b19)}
body{margin:0 auto;max-width:860px;color:var(--f);font-size:13px}
nav{display:flex;gap:5px;align-items:center;flex-wrap:wrap;margin-bottom:14px}
button,select{font:inherit;color:inherit;background:transparent;border:1px solid var(--line);border-radius:7px;padding:6px 9px}
button{cursor:pointer}button[aria-pressed=true]{background:var(--secondary,#7e8a9c25);border-color:var(--weak);font-weight:650}
select{margin-left:auto}option{background:var(--card,Canvas);color:var(--f)}
.row{display:grid;grid-template-columns:108px minmax(70px,1fr) 68px 67px;align-items:center;gap:10px;
border-bottom:1px solid var(--line);height:44px;text-align:right}
.row>*:first-child{text-align:left}.head{font-size:12px;height:32px;color:var(--weak)}
.track{margin-right:60px;position:relative;height:13px;border-radius:2px;background:var(--muted,#8592a51a)}
.track i{position:absolute;height:100%;top:0;left:0;border-radius:2px;background:var(--bar)}
.track em{position:absolute;top:-5px;height:23px;border-left:1px dashed var(--f);opacity:.7}
.track b{position:absolute;top:-4px;right:-60px;font-size:12px;font-weight:600;line-height:21px;
color:var(--f);background:var(--background,Canvas);padding:0 4px;border-radius:3px}
p{margin:10px 0 0;line-height:1.65;color:var(--weak);font-size:12px}
strong{color:var(--bar);font-weight:700}
@media(max-width:520px){body{font-size:12px}.row{grid-template-columns:83px minmax(68px,1fr) 48px 47px;gap:4px}
button,select{padding:5px;font-size:11px}.head{font-size:10px}.track{margin-right:47px}.track b{font-size:10px;right:-49px}nav{gap:3px}}
</style>
<nav><button data-v="long">学習 8,192</button><button data-v="short">学習 512</button><button data-v="core">線形演算</button><button data-v="local">局所演算</button>
<select id="seed" aria-label="初期値"><option value="-1">5本平均</option></select></nav>
<section id="rows" aria-live="polite"></section><p id="note"></p>
<script>
const D=/*ARCHIVE*/;
const labels={base:'Softmax',gate:'通常ゲート',transport:'新方式',kpa:'元KPA',fixed:'一部固定※',
linear:'線形版',linear_prior:'線形・単純',hybrid:'混合 9＋3'};
const seed=document.querySelector('#seed'),rows=document.querySelector('#rows'),note=document.querySelector('#note');
D.seeds.forEach((v,i)=>seed.add(new Option('seed '+v,i)));
let view='long';
function show(v){
 view=v;
 const core=v==='core'||v==='local',n=+seed.value;
 seed.disabled=core;
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.v===v));
 const avg=a=>n<0?a.reduce((a,b)=>a+b)/a.length:a[n];
 const items=core?D[v].map(([t,x,y])=>[t.toLocaleString(),x/y,x,y]):
 Object.entries(D[v]).map(([m,[s,p,t]])=>[labels[m],avg(s),avg(t)/1000,avg(p)]);
 const end=Math.max(1.25,...items.map(r=>r[1]))*1.04;
 const best=Math.min(...items.map(r=>r[3]));
 const name=v==='core'?'線形':'局所';
 const head=core?['系列長',name+'の速度比','標準 ms',name+' ms']:['方式','標準との速度比','千tok/s','保留PPL'];
 rows.innerHTML='<div class="head row">'+head.map(h=>'<span>'+h+'</span>').join('')+'</div>';
 for(const [label,r,x,y] of items){
 const row=document.createElement('div');row.className='row';
 row.innerHTML='<span>'+label+'</span><div class="track"><i style="width:'+100*r/end+'%;background:var('+
 (r<1?'--other':'--bar')+')"></i><em style="left:'+100/end+'%"></em><b>'+r.toFixed(3)+'×</b></div><span>'+
 x.toFixed(core?3:1)+'</span><span>'+(y===best&&!core?'<strong>'+y.toFixed(2)+'</strong>':y.toFixed(core?3:2))+'</span>';
 rows.append(row);
 }
 note.textContent=core?'RTX 5090 1台。注意の順逆伝播のみ。破線は標準Softmaxと同速。'+
 (v==='core'?' 線形版は全履歴を固定サイズの状態に集約。':' 局所KPAは幅64の現在区間と直前区間だけを読む。'):
 '125M・WikiText-103。破線は標準Softmaxと同速。PPLは低いほど良好。'+
 (n<0?'速度比は同一GPU内で比を取ってから平均。':'')+
 (v==='short'?' 各1,049万トークン。※分母のうちキー側の通過率を固定。':' 各629万トークン。混合は線形9層と通常ゲート3層。線形・単純は通過量だけで正規化。');
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>show(b.dataset.v));
seed.onchange=()=>show(view);show(view);
</script></html>
"""


if __name__ == "__main__":
    root = Path("research/kpa_transport")
    (root/"comparison.html").write_text(render(root))
