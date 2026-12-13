# 長期試験の最大学習率を入れ替える

最大LRを0.001で固定したWSD試験と、方式ごとに最大LRを選択するcosine試験では、通常ゲートとKPAの差が違って見える。同量cosine試験で各seedの2方式が終わった時点で、WSDでも最大LRだけ変えた場合の感度を確認することにした。

[長期比較](PROTOCOL.md)のseed 317、1543、4517、重み、データの抽出順、保留区画、3つの冷却分岐、short設定を再使用する。KPAは0.0015、通常ゲートは0.0006に固定する。[予備探索](../kpa_tuned/SELECTION.md)はcosineであり、WSDに最適なLRは不明。標準Softmaxは選択されたLRが元の0.001なので前の実験を再利用する。

最終9,766更新の保留NLLについてKPA−通常ゲートとKPA−標準Softmax、最大LR変更に伴う各方式の差を3 seedで示す。2,500と6,104更新の終点と公式検証は副次的に扱う。元の長期試験と異なる個体のGPUを使う。事後追試で、元の主比較や選択値を変更しない。

## 結果

方式別の最大LRを使うと、4,096万トークンでは3 seedともKPAが通常ゲートに勝った。約1億トークンでは全seedで逆転し、約1.6億でも同じ順序だった。標準Softmaxには全終点・全seedでKPAが勝った。

| 学習量 | KPA 保留PPL | 通常ゲート | 標準Softmax | KPA−ゲート 保留NLL | 同じ差の公式検証NLL |
|---|---:|---:|---:|---:|---:|
| 4,096万 | **47.831** | 48.593 | 54.578 | −0.0158 | −0.0085 |
| 約1億 | 36.123 | **35.563** | 38.707 | +0.0156 | +0.0177 |
| 約1.6億 | 32.550 | **31.800** | 33.968 | +0.0233 | +0.0259 |

各終点は共通の定常区間から分岐し、最後の10%で個別に学習率を下げている。逆転が起きた正確な時点は測っていない。評価には長期試験と同じ丸め済みの記録を使った。

最終時点でのKPA−ゲートの保留NLL差はseed 317、1543、4517の順に+0.0092、+0.0302、+0.0304 nat/token。方式ごとに0.001のときと比べると、KPAは0.0015で+0.0150、ゲートは0.0006で−0.0726。これによって共通LRでの差−0.0643が+0.0233になった。ゲートの改善が大きい。標準Softmaxに対しては最終平均で−0.0427。

別の保留区画で行った[cosineの同量追試](../kpa_tuned/README.md)でも、共通LRでKPAが通常ゲートに小差で勝ち、方式別LRで負けた。これら2つの試験は学習率の選択元を共有している。最長予算に合わせたLR探索や、ほかのコーパスでの追試はしていない。

[集計](rates_summary.json) ・ [共通LRの結果](README.md) ・ [グラフ](../kpa_tuned/overview.html)

## 再現

[元の長期比較](PROTOCOL.md)のlong*.jsonがあるディレクトリに6本を追加し、[探索](../kpa_tuned/SELECTION.md)のgrid*.jsonを指定する。保存された試験結果を検算するには最後の行を使う。

~~~bash
for s in 317 1543 4517; do
  python -m scripts.kpa_rope --rates --seed "$s" --out results_repro/long_run
done
python -m scripts.summarize_kpa_rates --root results_repro/long_run --grid results_repro/tuned
python -m scripts.summarize_kpa_rates | diff - research/kpa_long/rates_summary.json
~~~
