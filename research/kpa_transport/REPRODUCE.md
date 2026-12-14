# 再計算と再実行

## 保存結果の照合

リポジトリ直下で次を実行する。集計とグラフ生成はPython標準ライブラリだけを使う。公式テスト分割は読み込まない。

~~~sh
python -m scripts.summarize_kpa_transport
python -m scripts.summarize_kpa_context
python -m scripts.plot_kpa_transport
python -m unittest tests.test_transport_archive
~~~

集計は各方式の処理順、データと共通重みとゲートのハッシュ、抽出乱数の終状態、更新数、学習曲線、時間、保留区画、PPLとNLLの整合を検査する。長さ512の共通条件の集計には [以前のカーネル選定用データ](../kpa_joint_precision/precision.json) も必要。単体測定の中央値を各8本から再計算する。ソフトウェアの実行履歴やGPUの占有状況までは保存ファイルから証明できない。

## 実験用環境

今回使用したGPUはRTX 5090。PyTorch 2.11.0+cu128、Triton 3.6.0。既存の要件に加え、線形版だけ次を使用した。通常の実験環境を変更しないよう別の仮想環境で行う。下記は本測定で使ったPython用ホイールの識別情報。

| 追加パッケージ | バージョン | SHA-256 |
|---|---|---|
| fla-core | 0.6.1 | e8834fdee5f7886e9bc71923916d0e6c3bb2a3ff8ce4538dcc16d1f4190f2dd7 |
| einops | 0.8.1 | 919387eb55330f5757c6bea9165c5ff5cfe63a642682ea788a6d472576d81737 |
| packaging | 25.0 | 29572ef2b1f17581046b3a2227d5c611fb25ec70ca1ba8554b24b0e69331a484 |

FLAがこのBlackwellとTritonの組み合わせで一部のカーネルに互換性の警告を出した。使用経路は chunk_linear_attn。運用時は対応環境で再度数値照合と測定を行う。ここでの速度を他のバージョンへ外挿しない。

~~~sh
python -m pip install fla-core==0.6.1 einops==0.8.1 packaging==25.0
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 python -m unittest tests.test_transport tests.test_kpa_linear
python -m scripts.kpa_selectivity
python -m scripts.kpa_fla
~~~

## 言語モデルの学習

[データ準備手順](../../README.md) に従い、data_v3 に既存と同一のWT103訓練・検証用圧縮データを用意する。下記は各seedを1台のGPU上で直列実行する例。実験ではスクリプトごとにseedを別のGPUに分散し、同じスクリプトの同一seed内は同じ機体で処理した。重複実行を避けるため出力先の該当ファイルがあると停止する。

~~~sh
for s in 2713 5087 7351 9341 11213; do
    python -m scripts.kpa_transport --seed "$s"
    python -m scripts.kpa_context --seed "$s"
done
~~~

出力先は out/。保存済みの実験を上書きせず比較するには、別の親ディレクトリに kpa_joint_precision/precision.json を同じ相対配置で用意し、out/ の結果を新しい kpa_transport/ に入れて、両集計コマンドにそのディレクトリのパスを渡す。
