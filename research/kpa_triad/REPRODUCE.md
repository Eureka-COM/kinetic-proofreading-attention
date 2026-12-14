# 再計算と再実行

## 保存結果から再計算

リポジトリ直下で実行する。集計と図の生成にはPython標準ライブラリ、アーカイブ検査には追加でNumPyを使う。再学習せずに学習条件、分割、処理順、初期重み、乱数系列、保留区間、予算、判定と図を確認できる。

~~~sh
python -m scripts.summarize_kpa_triad
python -m scripts.summarize_kpa_disjoint
python -m scripts.summarize_kpa_triad_long
python -m scripts.plot_kpa_triad
python -m unittest tests.test_triad_archive tests.test_disjoint_archive tests.test_triad_long_archive
~~~

本試験は各seedの6条件がそろっていることを要求する。追試は本試験の先頭5組と同じ標本列を使ったことも照合する。集計の入力は各seedのJSON。初期値ごとに保留区間のNLLを平均して指数に戻し、得られたPPLを初期値間で算術平均する。対差はNLLのまま算出する。勝ち数は差が負の件数なので、置換による悪化の件数は正の値を数える。

## 再学習

[前段のセットアップ](../kpa_transport/REPRODUCE.md)と同じデータ・ライブラリを用意する。測定はRTX 5090、PyTorch 2.11.0+cu128、Triton 3.6.0、fla-core 0.6.1。FLAはこのBlackwell構成でTritonのバージョンに関する警告を出した。実運用では対応する構成で精度と速度の再検証が必要。FLAの照合は長さ513、局所KPAは513、重複版Softmaxは384、直接計算版Softmaxは512と8192で行う。これらは学習中の全入力での誤差を保証しない。

~~~sh
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 python -m unittest tests.test_triad tests.test_flash_adjacent
for seed in 1301 3511 5557 7523 9601 11551; do
    python -m scripts.kpa_triad --seed "$seed"
done
for seed in 1301 3511 5557 7523 9601; do
    python -m scripts.kpa_disjoint --seed "$seed"
done
for seed in 1987 4271 8179; do
    python -m scripts.kpa_triad_long --seed "$seed"
done
python -m scripts.kpa_triadspeed
python -m scripts.summarize_kpa_triad out
python -m scripts.summarize_kpa_disjoint out
python -m scripts.summarize_kpa_triad_long out
~~~

開始時に空の out ディレクトリを使う。seed間は独立。各seed内の方式は一台のGPUで指定順に実行する。公式テストデータは使わない。速度試験は合成入力で行い、最適化器の状態を同じモデルの重複版と直接計算版で共有する。ここでの学習損失を品質比較に使わない。学習時間、BF16、逆伝播のatomic加算の順序により数値は変動する。

## 送付したコードの照合

[manifests](manifests/)には各試験の起動時の入力ファイルのSHA-256と、現在の実装からその時点のソースを復元する差分がある。学習先で使ったものと同じPythonファイルを新しい空間に展開する例を示す。この実験を追加したコミットで実行する。

~~~sh
for phase in main disjoint speed extended; do
    python -m scripts.kpa_triad_sources "$phase" --out "source-$phase"
done
~~~

データ、精度検査用JSON、wheel本体はこのコマンドの出力に含まれない。各一覧にあるハッシュで別途照合する。主要な違いは起動時に必要だった集計定数のみを含むファイル、局所層の追加オプション、遠方文脈の検査方法。mainの保存値は隣接した窓の診断を含む。入力の一部に予測対象と同じ位置が現れるため、集計では形状と有限性だけを確認し、効果量には使わない。現在の学習コードでは離れた保留区間に修正済み。再実行で同じ診断を行うには現在のコードを使う。

## 初期倍率を合わせた試験の記録

extended の各ファイルでは、bias_range は置換前の全域ゲートモデルの値。局所ゲートで実際に使った初期バイアスは local_bias に保存される。gain は校正用の2系列を通した後の局所6層×12ヘッドの平均倍率である。局所KPAと倍率調整ゲートの同じ位置の値を引き、絶対値の最大が0.003を超えた試行は受け入れない。射影重みは全域ゲートの作成時にハッシュ化し、局所層の置換後にAdamWを作り直す。調整後のバイアスも学習中は更新する。

最初の560更新と追加の80更新を使う分岐は6方式試験と同じ。本線の冷却は2,189更新目に始まる。時間の測り方は、6方式の本線では更新ごとに同期し、同量追試では定期記録時と分岐・終端で同期する。異なる試験の絶対速度を直接割らず、同じ試験・同じseed内での速度比を使う。
