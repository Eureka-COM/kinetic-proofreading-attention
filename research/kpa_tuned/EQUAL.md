# 学習率を選択した後の同量追試

[1,500秒試験](PROTOCOL.md)の最初の2方式の結果を各seedで確認した段階で追加。ゲートとKPAでは予備試験で選んだ学習率が違う。最大LRを一律にした長期試験では、方式ごとにLRを選ぶ運用での同量の差が分からない。時間制約を外した場合に順位がどうなるか確認する。

- 同時間試験のseed 859、3371、7187とデータ区画、学習順、共通初期値、ゲートの重み、バッチ構成、モデル、通常KPAのshort設定を再使用。LRは選択済みのKPA 0.0015、通常ゲート 0.0006、標準Softmax 0.001に固定。探索は追加しない。
- すべて9,766更新（160,006,144トークン）。予備探索と同じく更新数に対して最初の6%で線形に増やし、その後はcosineで最大値の10%まで下げる。各seedで3方式を同じGPUで順序を回して学習。速度は主指標にしない。コンパイルを含む。
- 主比較は保留NLLのKPA−通常ゲート、次いでKPA−標準Softmax。各差の符号と平均、3 seedが同方向で絶対平均差が0.02 nat/token以上かを示す。公式検証は副次、公式テストは使わない。結果が同時間試験と異なる場合も両方を掲載する。
- 事後の追試であり、同時間試験との比較ではトークン数に加え、別GPUでの再学習と、経過秒数から更新数への学習率スケジュールの変更も含む。固定LR・WSDの長期実験とは保留区画も異なる。一般化や統計的有意性は主張しない。

## 学習率だけを変える追加試験

同量追試で各seedの先頭1方式の結果が出た段階で追加した。4層配置の探索が継続条件に届かなかったため、その追試用に見込んだ時間を使う。固定LRのWSD試験と学習率を選んだcosine試験で順位が違っても、それだけではLRによるものか区別できない。

同量追試と同じ3 seed、全9,766更新、cosineでKPAと通常ゲートを両方とも最大LR 0.001で再学習。Softmaxはすでに0.001であり再利用する。方式ごとにLR変更前後の保留・公式検証のNLL差を取り、対ゲートの差の変化をseedごとに分解する。再学習ではGPU個体が異なる。この6本は事後の感度分析に限定し、保留結果による学習率の再選択には使わない。

## 再現と検算

通常の1,500秒試験の結果3本と探索3本、kernel.jsonを同じ出力先に準備する。[学習率の選択と再現手順](SELECTION.md)の後に実行できる。保存済みの探索と選択値を使う場合は、最後の2行で集計を検算できる。

~~~bash
d=results_repro/tuned
for s in 859 3371 7187; do
  python -m scripts.kpa_equal --seed "$s" --grid "$d" --out "$d"
  python -m scripts.kpa_equal --common --seed "$s" --grid "$d" --out "$d"
done
python -m scripts.summarize_kpa_equal "$d"
python -m scripts.summarize_kpa_equal "$d" --common
python -m scripts.summarize_kpa_equal | diff - research/kpa_tuned/equal.json
python -m scripts.summarize_kpa_equal --common | diff - research/kpa_tuned/sensitivity.json
~~~
