# 1,500秒試験に先立つ学習率の選択と数値確認

## 学習率

125M・長さ512・各条件4,096万トークンを2 seed。表は公式検証PPLの算術平均。選択には[各seedの丸め前の平均NLL](selection.json)を使用した。

| 方式 | 0.0006 | 0.001 | 0.0015 | 採用LR |
|---|---:|---:|---:|---:|
| 部分RoPEのKPA | 45.44 | 40.70 | 39.16 | 0.0015 |
| 通常ゲート | 41.80 | 42.76 | 50.35 | 0.0006 |
| 全幅RoPEのKPA | 48.73 | 43.19 | 40.67 | 0.0015 |
| 初期倍率調整ゲート | 46.20 | 43.13 | 49.40 | 0.001 |
| 標準Softmax | 47.73 | 46.15 | 52.69 | 0.001 |

KPAの優位はどの学習率でも成立するわけではない。0.0006では通常ゲートの方が良い。KPAと通常ゲートは試した範囲の端を選んでおり、範囲外の最適値は不明。今回の選択値を長い試験に移した。過去の短時間試験でどこまで選択誤差が効いたかは、seed、GPU、学習時間、評価分割も変わるため特定できない。

## 高速化の影響

[同じ8条件の再学習](fidelity.json)で、各条件のKPAの検証損失を比較した。

- FP32での配置変更（packed）はLR 0.001の両seedで記録した平均NLLが元と一致。全学習ステップの重みや勾配を逐次比較したわけではない。
- BF16保存と統合逆伝播を併用したcombinedは3つのLR×2 seedで、通常のKPAに対するNLL差が平均+0.00238、最大+0.00691 nat/token。正の値は悪化。事前の探索条件（平均+0.01以下、最大+0.03以下）を満たした。最終試験で追加の成績を測る。最大6例の観測で同等性は主張しない。
- [単体とモデルの勾配照合](../kpa_long/KERNELS.md)では、combinedの勾配は通常版から変化している。採用した学習率は通常版から引き継ぐ。

## 再現手順

作業ディレクトリはリポジトリ直下。データ準備後、探索の3本と数値確認は独立。グリッド全体が揃ってから選択する。次のコマンドでは測定済みカーネル設定を使う。再測定する場合は[カーネル測定](../kpa_long/KERNELS.md)の結果から選び直す。

~~~bash
d=results_repro/tuned
mkdir -p "$d"
for i in 0 1 2; do
  python -m scripts.kpa_tuned --index "$i" --out "$d"
done
python -m scripts.kpa_transfer --out "$d"
python -m scripts.summarize_kpa_tuned "$d" > "$d/selection.json"
python -m scripts.summarize_kpa_transfer "$d" --kernel > "$d/exploratory_kernel.json"
cp research/kpa_tuned/{kernel,extra_kernel}.json "$d/"
for s in 859 3371 7187; do
  python -m scripts.kpa_wall --seed "$s" --grid "$d" --out "$d"
done
python -m scripts.summarize_kpa_tuned "$d" --final
python -m scripts.summarize_kpa_transfer "$d" --final
~~~

検算は標準ライブラリだけで実行できる。

~~~bash
python -m scripts.summarize_kpa_tuned | diff - research/kpa_tuned/selection.json
python -m scripts.summarize_kpa_transfer | diff - research/kpa_tuned/fidelity.json
python -m scripts.summarize_kpa_transfer --kernel | diff - research/kpa_tuned/exploratory_kernel.json
~~~
