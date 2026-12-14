"""Build a self-contained view of the mechanism probes from their saved records."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"research"/"kpa_directions"


def render():
    def read(name):
        return json.loads((ROOT/(name+".json")).read_text())
    data = dict(binding={n: d["summary"] for n, d in read("binding")["sizes"].items()},
                stress={rho: d["summary"] for rho, d in read("stress").items()},
                evidence=read("evidence")["summary"], rank=read("rank"))
    return HTML.replace("/*DATA*/", json.dumps(data, allow_nan=False))


HTML = """<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KPAの次の用途を検証する</title>
<style>
:root{color-scheme:light dark;--line:var(--border,#8895a64a);--base:var(--muted,#8598ac1e);--a:var(--chart-1,#117c84);--b:var(--chart-2,#ce8731);--c:var(--chart-3,#7b73c4)}
body{color:var(--foreground,CanvasText);margin:0 auto;max-width:790px;font:13px/1.5 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
nav,header{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
button,select{color:inherit;font:inherit;padding:6px 9px;background:transparent;border:1px solid var(--line);border-radius:7px}
button{cursor:pointer}button[aria-pressed=true]{font-weight:650;border-color:var(--a);background:var(--secondary,#8495ac22)}
header{margin:15px 0 8px;justify-content:space-between;font-weight:650}
select{font-size:12px;font-weight:400}option{color:var(--foreground,CanvasText);background:var(--card,Canvas)}
label{display:inline-flex;align-items:center;gap:4px;color:inherit;font-size:12px;margin-right:14px}
i{display:inline-block;width:9px;height:9px;border-radius:2px}
.row{display:grid;grid-template-columns:125px 1fr;gap:12px;align-items:center;min-height:63px;border-bottom:1px solid var(--line)}
.bar{display:grid;grid-template-columns:1fr 57px;gap:6px;align-items:center;text-align:right;font-size:12px;line-height:18px}
.bar div{height:8px;background:var(--base);border-radius:2px}
.bar b{display:block;height:8px;border-radius:2px}
p{margin:10px 0 0;font-size:12px;opacity:.86;line-height:1.6}
@media(max-width:490px){body{font-size:12px}.row{grid-template-columns:92px 1fr;gap:6px}button,select{font-size:11px;padding:5px}label{font-size:11px;margin-right:7px}.bar{gap:4px}}
</style>
<nav><button>似たキーの誤受入</button><button>記憶の干渉</button><button>計算の打ち切り</button><button>複数の観測</button></nav>
<header><span id="caption"></span><select aria-label="比較条件" id="size"></select></header>
<section aria-live="polite"><div id="legend"></div><div id="rows"></div><p id="note"></p></section>
<script>
const D=/*DATA*/,get=id=>document.getElementById(id),sel=get("size"),btn=Array.from(document.querySelectorAll("button"));
let mode=0;
const colors=["var(--a)","var(--b)","var(--c)"];
function draw(){
 const data=[],v=sel.value;
 let tags,title,note;
 if(mode===0){
    title="未登録のキーを受け入れた割合 ↓";
    tags=["違う項目の類似度 0","0.5","0.8"];
    for(const [m,label] of Object.entries({minimum:"最小一致",soft_min:"滑らかな最小値",dot:"内積",flux:"KPA通過量",cyclic_flux:"KPA・順序平均"}))
      data.push([label,["0.0","0.5","0.8"].map(t=>D.stress[t][m].spurious)]);
    note="2ビットの辞書、512件、12 seedの合成試験。4項目のうち1項目だけ異なる。判定閾値は無作為に項目を入れ替えた校正用データで決め、類似度を変えても固定した。";
 }else if(mode===1){
    title="似たキーが集まる場合の最新値正答率 ↑";
    tags=["ノイズなし","弱いノイズ","強いノイズ"];
    for(const [m,label] of Object.entries({raw:"元のキー",sum_sign:"符号の投影",bind:"4項目の積",fourier:"フーリエ特徴",table:"非圧縮の辞書"}))
      data.push([label,["0.0","0.15","0.55"].map(t=>D.binding[v].grouped[t][m])]);
    note="書き込み先は既知。12 seedで、読み出し時だけにノイズを加えた。上の4方式は64×64の再帰状態。辞書は全キーを別に保存するので必要な容量が異なる。";
 }else if(mode===3){
    title="登録済みのキーを正しく受け入れた割合 ↑";
    tags=["観測1回","4回","16回"];
    for(const [rho,label] of [["0.0","独立"],["0.5","誤差の相関 0.5"],["1.0","同じ誤差"]])
      data.push([label,[1,4,16].map(n=>D.evidence[v+"/"+rho+"/"+n].soft_min.correct)]);
    note="未登録キーとの相違は1項目で類似度0.8。観測を平均してから、4項目の一致度の滑らかな最小値で判定した。条件別に誤受入率0.8%を目標に再校正。512件、評価12 seed。実際の文章で独立した観測が得られるかは未確認。";
 }else{
    title="上位4件の特定に残るキー読出し量 ↓";
    tags=["1件ずつ選べる場合","32件単位の場合"];
    for(const [m,label] of Object.entries({flux:"KPA通過量",flux_norm:"KPA＋ノルム",dot_norm:"内積＋ノルム"}))
      data.push([label,[D.rank[v][m].pair_fraction,D.rank[v][m].tile_fraction]]);
    note="全キー64成分を読む量を100%とした理論値。ノルム版は追加の3成分を含む。全方式が48件すべてで対応キーを上位4件に含めた。実機速度や注意出力の誤差は測っていない。";
 }
 const limit=mode===2?1.05:1;
 get("caption").textContent=title;
 get("legend").innerHTML=tags.map((t,i)=>'<label><i style="background:'+colors[i]+'"></i>'+t+'</label>').join("");
 get("rows").innerHTML=data.map(([name,list])=>'<div class="row"><span>'+name+'</span><div>'+list.map((x,i)=>
 '<div class="bar"><div><b style="width:'+100*x/limit+'%;background:'+colors[i]+'"></b></div><span>'+(x*100).toFixed(2)+'%</span></div>').join("")+'</div></div>').join("");
 get("note").textContent=note;
}
function choose(i){
 mode=i;btn.forEach((b,j)=>b.setAttribute("aria-pressed",i===j));
 sel.replaceChildren();sel.hidden=i===0;
 for(const n of [[],[32,128,512],[8192,2048],[2,32]][i])sel.add(new Option(n+(i===3?" ビット":" 件"),String(n)));
 draw();
}
btn.forEach((b,i)=>b.onclick=()=>choose(i));sel.onchange=draw;choose(3);
</script></html>
"""


if __name__ == "__main__":
    (ROOT/"comparison.html").write_text(render())
