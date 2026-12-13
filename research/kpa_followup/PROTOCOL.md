# KPAの読み出し配分と出力倍率を切り分ける追試

## 操作した量

あるヘッドのある行で、未来を除いたキーごとに
\(u_j=k_{0j}S_j^{(3)}\)、\(l_j=k_{0j}\sum_{m=1}^3 S_j^{(m)}/D_j^{(m)}\)
と置く。\(D=k_++k_{off}\)、\(S\) はその段までの生存率の積。
元のKPAは次の二因子に分けられる。

\[
 y = G \sum_j p_j v_j,\qquad
 p_j = \frac{u_j}{\sum_i u_i},\qquad
 G = \frac{\sum_j u_j}{1 + \sum_j l_j}.
\]

\(G\) は1を超えうる。行正規化で消える成分には減衰も増幅も含まれる。
全てのキーが同じ統計量を持つ場合、長さ \(n\) での倍率は \(u/(1/n+l)\) に等しい。
この式が以下の固定倍率と近似の出発点になる。

| ID | 読み出し配分 | 倍率 |
|---|---|---|
| full | 標準SDPA、全64次元RoPE | 1 |
| dot | SDPA、先頭16次元RoPE | 1 |
| gate | 同上 | クエリ入力の線形変換にsigmoid、初期値0.5 |
| dot_fixed | 同上 | 位置のみ |
| dot_mass | 同上 | KPAと同じG |
| dot_mean | 同上 | 内積と二乗距離の各接頭辞平均から計算 |
| dot_recent16 | 同上 | 直近16件の平均流束と平均負荷から計算 |
| proof | KPAのp | 1 |
| proof_fixed | KPAのp | 位置のみ |
| kpa | KPAのp | G |

- full以外は全て先頭16次元だけを同じ周波数で回転する。proofは極小分母のみ下限を設けた正規化で、公開NOABSTの分母に加える定数とは異なる。
- 位置のみの倍率は内積と距離をゼロ、速度パラメータを初期値として上式で計算し、訓練中も固定する。初期モデルの実測平均を一致させた対照ではない。
- dot_meanは各段で平均内積と平均二乗距離を累積和から求める。非線形変換と平均は一般には交換できない。出力配分には全履歴のSDPAを使う。
- dot_recent16は \(w=\min(n,16)\) として、直近 \(w\) 件の \(\sum u/(w/n+\sum l)\) を使う。短い行では厳密な倍率になる。全履歴のSDPAはそのまま残る。追加計算は固定窓で系列長に比例する。実装上は窓と特徴次元を持つ中間テンソルができる。速度向上やGPUのメモリ節約は保証しない。
- dot_massは配分の置換を調べるための対照であり、全対全の照合費用が残る。proof_fixedも全対全照合を行う。

## データと選択手順

WikiText-103 raw v1の各分割の非空行を区切りなしで連結してUTF-8化。訓練は最初のシャードの先頭800万バイトから復元抽出する。バッチ4、系列長64、500更新で延べ128,000バイトを予測する。検証は先頭16,384、テストは先頭65,536の予測対象を使い、各分割に最初の入力1バイトが別途ある。系列長256の評価も同じ文字列を区切り直し、対象バイトを一致させる。窓間に状態の引き継ぎはない。損失の単位はbits/byte。公開稿のGPT-2 BPE PPLとは直接比較できない。

2層、幅64、1ヘッド、SwiGLU中間幅160、重み共有、FP32。AdamW、β=(0.9,0.95)、減衰0.01、勾配クリップ1、10%の線形warmup後にピークの10%までcosine減衰。最大LR 0.002と0.006、seed 42・137・2026。モデル間で共通の初期テンソルとサンプル順を一致させる。各方式で500更新時点の検証平均が低いLRを選択。選択後の3 seedはLR選択と共用しており、独立な追認ではない。個別の学習時間は共有CPUでの経過時間であり、方式間の速度比較には使わない。追加のrecent群では負荷調整のため一時停止も入った。

最初の9方式を2群に分けて実行した。学習済みkpaの重みを凍結し、テスト冒頭16,384予測で両層同時に倍率や配分を交換した。positionの各層・位置別平均は検証入力から原モデルで計算した。次の重複しない16,384予測で同方向か確認し、均等配分・注意出力ゼロ・直近4/16件の倍率も測った。後の層のQ/K/Vは前の層の変更を受けて再計算される。dot_recent16の新規訓練はこの結果を見て追加した探索で、共通のテスト区間に一部重複がある。テストを使った手法開発を含むため独立データでの再検証が必要。

## 再現手順

リポジトリ直下でrequirements.txtの環境を使う。元のParquetは [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext) の公開データ。下の準備処理は必要な3ファイルのみを取得する。すでに保存してある場合はそのディレクトリを指定できる。

```bash
python - <<'PY'
from scripts.prepare_data_v3 import URLS, download_parquet
for key in ('wt103_train_0','wt103_val','wt103_test'):
    download_parquet(key, URLS[key])
PY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cache=data_v3
out=results_repro/followup
python -m scripts.kpa_factorial "$cache" "$out/mass" --modes kpa dot_mass dot_mean dot_fixed
python -m scripts.kpa_factorial "$cache" "$out/route" --modes proof proof_fixed full dot gate
python -m scripts.kpa_intervene "$cache" "$out/mass" "$out/interventions.json" --offset 0
python -m scripts.kpa_intervene "$cache" "$out/mass" "$out/replication.json" --offset 16384
python -m scripts.kpa_factorial "$cache" "$out/recent" --modes dot_recent16
python -m scripts.kpa_window "$cache" "$out" "$out/window.json"
python -m scripts.bench_kpa_decode "$out/decode.json"
python -m scripts.summarize_kpa "$out" > "$out/summary.json"
python -m unittest discover -s tests -v
python verify_unit.py --ideas BASELINE,IDEA-104-ISO,ABL-104-GATE,ABL-104-ELMGATE,ABL-104-SINGLE,ABL-104-NODIST,ABL-104-NOABST,KPA-DOT,KPA-GATE,KPA-DOT-FIXED,KPA-PROOF-FIXED,KPA-RECENT16
```

入力とサンプル開始位置はint64配列のSHA-256をprotocol.jsonに記録。学習済み重みは再現用出力先にのみ保存。各実験は新規の出力先を要求する。125Mの速度目標の再集計には公開済みのresults_v3を使用する。KVキャッシュ測定は乱数で初期化した幅768・12ヘッドの単一注意層で、投影・位置回転・キャッシュ追記・注意・出力投影を含む。ウォームアップ4組後に実行順を交互に変え、同じ末尾位置5回の平均を21組記録する。FFN、語彙投影、サンプリング、事前のキャッシュ構築と層間処理は含めない。
