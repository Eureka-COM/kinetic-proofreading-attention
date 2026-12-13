# 融合カーネルの内積と勾配集計

合成入力で長さ512の更新を最も速くした変更は、内積の被乗数をBF16にするものだった。8組とも前回のcombinedより速かったが、速度比の中央値は1.0077倍。長さ2048では従来のshortに対する全モデル勾配の相対L2差が3.48%になった。長さ512で1.015倍以上、両方の長さで勾配差3%以下という[事前条件](PROTOCOL.md)を満たさず、[同時間追試](../kpa_balanced/PROTOCOL.md)には前回と同じcombinedを使った。

125M級、RTX 5090で合成入力を使用。全方式でQ/K/Vの保存はBF16。更新時間は3更新ずつ計8組の中央値。速度比は各組内で割った値の中央値。勾配差は測定前後の大きい方。

| 内積・勾配の集計 | 512 ms | 速度比 | 勾配差 | 2048 ms | 速度比 | 勾配差 |
|---|---:|---:|---:|---:|---:|---:|
| TF32・通常（combined） | 185.20 | 1.0000 | 1.58% | 281.32 | 1.0000 | 1.61% |
| TF32・キー別 | 186.16 | 0.9953 | 1.58% | 284.05 | 0.9902 | 1.61% |
| BF16・通常 | 183.89 | 1.0077 | 2.56% | 276.38 | 1.0180 | 3.48% |
| BF16・キー別 | 186.15 | 0.9950 | 2.56% | 284.93 | 0.9875 | 3.48% |

各条件の単層出力は同じ内積精度の2パス版と一致し、Q・Kが近い場合も含め全入力勾配の相対L2差は最大0.000058未満。内積精度の違いを含む上表の比較とは基準が異なる。キー別集計を加えるとどちらの精度でも速度は落ちた。測ったタイルは固定で、別の長さやGPUでの順位は不明。2つの変更は明示的に指定した場合のみ使える。

[実測記録](precision.json) ・ [判定](summary.json) ・ [前の比較](../kpa_long/KERNELS.md)

~~~bash
python -m scripts.kpa_joint_precision --out results_repro/precision
python -m scripts.summarize_kpa_joint_precision results_repro/precision/precision.json
python -m scripts.summarize_kpa_joint_precision | diff - research/kpa_joint_precision/summary.json
python -m unittest tests.test_precision_archive
~~~

前のcombinedと同じオプションに `--flash-dot-prec bf16` を加えると内積の被乗数がBF16になる。キー別集計は `--flash-variant reuse` を `--flash-variant reduce` に置き換える。いずれも実験用。

## 一度に処理する系列数

[合成入力の測定](microbatch.json)と[集計](microbatch_summary.json)。長さ512、1回のパラメータ更新に合計32系列、16,384トークン。1回に4、8、16、32系列を通し、それぞれ8、4、2、1回分の勾配を集計した。入力はGPU上に置き、勾配クリップとAdamWを含む3更新を1組とした。方式内で一度に処理する系列数の順を入れ替え、2 seedで方式の順を反転した。下表は合計16組の時間の中央値から換算した千tok/sと、8系列に対する32系列の組内速度比の中央値。

| 方式 | 4 | 8 | 16 | 32 | 32対8 | 32のピークGiB |
|---|---:|---:|---:|---:|---:|---:|
| KPA combined | 65.9 | 81.7 | 90.1 | 92.0 | 1.126 | 16.95 |
| KPA packed | 62.3 | 76.5 | 83.4 | 85.4 | 1.116 | 17.80 |
| 標準Softmax | 74.8 | 94.8 | 106.5 | 110.1 | 1.162 | 17.23 |
| 通常ゲート | 72.3 | 91.9 | 103.4 | 106.8 | 1.163 | 17.52 |

同じ更新でKPAは速くなるが、標準Softmaxも速くなる。combinedの標準Softmaxに対する速度は8系列で約86%、32系列では約84%になった。32系列のKPAだけを以前の8系列での速度目標と比べて追いついたと解釈できない。

**通常実行同士の数値差**　学習前の同じ重み・同じ入力を使って8系列を2回実行。全勾配の相対L2差は2 seedの最大で、combined 0.729%、packed 0%、標準Softmax 0.446%、通常ゲート0.706%。8対32系列では順に0.761%、0.278%、0.524%、0.747%。全ケースで記録した平均損失差は0。同じ設定でも差が出ることと、保存精度やカーネルの変更が無害であることは別問題である。この測定は異なる注文・初期値での比較に使える誤差の上限を与えない。

~~~bash
python -m scripts.kpa_microbatch --out results_repro/precision
python -m scripts.summarize_kpa_microbatch | diff - research/kpa_joint_precision/microbatch_summary.json
~~~
