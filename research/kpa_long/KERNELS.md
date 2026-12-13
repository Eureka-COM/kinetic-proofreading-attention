# 125M KPAのGPU実測

RTX 5090、PyTorch 2.11.0+cu128、Triton 3.6.0。全て合成入力。1回の更新は16,384トークン、4マイクロバッチの順逆伝播、勾配クリップ、AdamWを含む。各方式をウォームアップし、同じモデルとオプティマイザを更新しながら順序を入れ替える。時間は各方式の中央値、速度倍率は組ごとの従来時間÷候補時間の中央値。データ抽出・転送と評価を含まない。別のGPU注文間の絶対時間は比較しない。

## 同時に測った5方式

[実測値](packed.json)と[再集計](packed_summary.json)。4更新の平均を1測定として各10組。各方式を各順番に2回ずつ置いた。全方式でTF32内積とFP32累積を使う。以下の「FP32」は入力の回転後にどの精度で保存するかを示す。回転前の投影はBF16 autocast。

| 方式 | 512 ms/更新 | 512 速度比 | 2048 ms/更新 | 2048 速度比 | 初期勾配の相対L2差、512 |
|---|---:|---:|---:|---:|---:|
| 従来 short | 222.54 | 1.000 | 351.48 | 1.000 | 基準 |
| packed | 205.17 | 1.085 | 334.14 | 1.052 | 0 |
| native | 201.82 | 1.103 | 321.86 | 1.092 | 1.562% |
| joint | 197.26 | 1.128 | 309.85 | 1.134 | 0.786% |
| combined | 189.50 | 1.175 | 282.19 | 1.246 | 1.563% |

- **packed** はRoPEと配置変更を1本のカーネルにまとめ、Q/Kを幅64のままFP32で保持。回転中の各積を元と同じBF16に丸める。旧CLIの同名のvariantとは異なるので以下の指定を使う。
- **native** はpackedの保存形式をBF16に変更。**joint** はpackedの逆伝播で各タイルのスコアを一度だけ再計算し、dQをFP32のatomic加算で蓄積。**combined** は両方を使う。
- RoPEの単体照合は長さ513、回転幅16・64でQ/K/Vと入力勾配が一致。全モデルの比較は同じ重みと合成入力で初期と更新後に各1回ずつ行った。packedは両方の長さで全logit・勾配の最大差が0だった。これは全入力での一致の保証にはならない。jointはlogitが一致しても勾配は変わった。combinedの更新後の勾配差は512で0.285%、2048で0.252%。速度だけを根拠に既定値を変更しない。
- 2048は長文の計算コストの測定。長さ512で訓練したモデルの外挿性能や、同じ秒数での検証品質は別途調べる。

## この比較に至るまで

1. [dKVの60条件](dkv.json)から、γ勾配をキー別の部分和にするreduce、32×16、2 warpsを選んだ。コアは1.901→1.810 ms。更新全体の速度比は512で1.046だが、8組で0.802〜1.142とばらついた。[次の注文](heads.json)では1.012、9組で1.011〜1.015。事前条件の両方で1.015倍を満たさないため、主試験は従来設定を保持した。長さ137でQとKが近い入力ではTF32の最大絶対誤差は両設定とも約0.0188。通常入力での約0.00266より大きい。試験の許容誤差は各出力・勾配の最大スケールを反映する。
2. 同じ2台目でdKV変更とBF16直接読み込みを併用すると512で1.081倍。長さ513、TF32の比較では最初に不一致を検出した勾配の131,328個中18個が許容誤差を超えた。FP32直接読み込みは一致した。[照合と選択](kernel_summary.json)。
3. [独立の統合逆伝播試験](joint.json)で、10条件のうち32×16、2 warpsを選んだ。再計測したコアの中央値の比は512、2048、8192でそれぞれ1.139、1.120、1.145倍。8192は1系列、前2つは合計4,096トークン。4回の再試行でdQが最大2.98×10⁻⁸変動した。従来設定に対するdQの相対L2差はそれぞれ9.94×10⁻⁶、7.53×10⁻⁶、6.27×10⁻⁶。別のBF16直接読み込み検査では、GPU上で1段階の丸めを超える差もあった。単層での小さい誤差が、全モデルでそのまま小さいとは限らない。

## 再現

リポジトリ直下で保存済みファイルを検算する。

~~~bash
python -m scripts.summarize_kpa_dkv | diff - research/kpa_long/kernel_summary.json
python -m scripts.summarize_kpa_packed | diff - research/kpa_long/packed_summary.json
python -m scripts.summarize_kpa_packed --extra | diff - research/kpa_tuned/extra_kernel.json
~~~

新しい測定は別のディレクトリを使用。headsは先に測定したdkvを読み込む。デバイスを変えて再現性を調べる場合は各コマンドを別々に実行する。

~~~bash
python -m scripts.kpa_dkv --out results_repro/kernels
python -m scripts.kpa_heads --dkv results_repro/kernels/dkv.json --out results_repro/kernels
python -m scripts.kpa_joint --out results_repro/kernels
python -m scripts.kpa_packed --out results_repro/kernels
~~~

V3の学習コマンドでFP32の融合配置を使うときは次の引数を指定する。各試験の出力先は分ける。

~~~text
--ideas KPA-MATCHED --kpa-backend flash --flash-variant reuse --flash-tiles 32 32 64 16 --flash-launch 4 1 4 1 --flash-direct --flash-layout fp32
~~~

combinedの試験では上の末尾のfp32をnativeに変更し、さらに次を付ける。統合逆伝播では末尾のタイル形状・起動設定が逆伝播全体に使われる。

~~~text
--flash-joint --flash-dkv-tiles 32 16 --flash-dkv-launch 2 1
~~~

## 直近512キーに限定した推論

同時間試験の最初の結果を見てから追加した実験。通常の窓制限版（window）は古いキーの重みを0にするが内積を計算する。localでは各クエリタイルの最初の行から見ても古すぎるキータイルを丸ごと飛ばす。窓の左端にかかるタイルは従来通りマスクする。系列長をT、窓幅をWとすると、計算するペア数はおおむねT×W。ヘッド幅とタイル形状を固定する場合の見積もりである。

125Mの初期重み、1系列、FP32融合配置、BF16 autocast。トークン埋め込みから全ブロックを通り、最後の位置だけで出力語彙に射影。入力はすでにGPU上にあり、コンパイル後9組の[測定](prefill.json)。スコア行列全体を保持しない。KVキャッシュの作成や逐次生成、訓練は計測対象外。

| 長さ | 全履歴 ms | 直近512の従来計算 ms | 同じ窓でタイル省略 ms | 窓制限同士の速度比 |
|---|---:|---:|---:|---:|
| 512 | 2.51 | 2.51 | 2.51 | 1.00 |
| 2,048 | 7.23 | 7.48 | 5.44 | 1.38 |
| 8,192 | 49.65 | 52.11 | 16.99 | 3.06 |
| 16,384 | 161.96 | 168.13 | 32.85 | 5.12 |

窓制限の2方式で、合成QKVに対する全位置の1層の出力、モデルの最終位置の全logitは各長さで最大絶対差0。全履歴と窓制限では読み出しの意味が違う。8,192・16,384での精度は測定していない。

使用時はKPA-MATCHEDのFlashバックエンドでモデルをevalにし、各層に `block.attn.flash_read = "local"` を設定して `torch.no_grad()` の中で推論する。`"plain"` で全履歴に戻る。下位APIは `flash_kpa_heads(..., read="local", span=512)`。

~~~bash
python -m scripts.kpa_prefill --out results_repro/prefill
python -m scripts.summarize_kpa_prefill | diff - research/kpa_long/prefill_summary.json
~~~
