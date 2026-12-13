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
