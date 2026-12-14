# 共通初期値と学習率の再検証

## 保存済みの実験

リポジトリ直下で実行。集計と図はPython標準ライブラリ、アーカイブ検査には加えてNumPyを使う。

~~~sh
python -m scripts.summarize_kpa_bias
python -m scripts.summarize_kpa_lowrate
python -m scripts.plot_kpa_bias
python -m unittest tests.test_bias_archive tests.test_lowrate_archive
~~~

集計は6条件×6 seedの実行順、モデル構成、初期重み、学習率、標本列、予算、評価区間を照合する。各JSONの source_sha256 は起動時の [env.sha256](env.sha256) のハッシュ。低学習率の追加試験は [low.sha256](low.sha256) を使用。2試験で異なるPythonファイルは kpa_bias.py のみ。初回に使った版はコミット 496c953 で復元できる。

~~~sh
grep '\.py$' research/kpa_bias/low.sha256 | sha256sum -c --quiet
git show 496c953:scripts/kpa_bias.py | sha256sum
grep 'scripts/kpa_bias.py' research/kpa_bias/env.sha256
~~~

前回と同じ初期値の3組は [前回の結果](../kpa_triad/README.md) も参照する。ヘッド別バイアスや損失の差は実測値をそのまま記録し、前回との数値一致を強制しない。今回の条件内では学習率だけを変えた2モデルの全初期パラメータハッシュの一致を要求する。前回の実験コードの復元情報には、冷却関数へ最大LRを渡す変更前の差分を追加した。

## 再学習

[前段の環境](../kpa_triad/REPRODUCE.md) と同じデータ、PyTorch 2.11.0+cu128、Triton 3.6.0、fla-core 0.6.1、RTX 5090を使用した。FLAはBlackwell上のこのTritonバージョンに対して互換性の警告を出す。今回使用した演算は chunk_linear_attn。直接計算版の局所Softmaxは各機体で長さ8,192の出力と3勾配を照合した。KPAとFLAの全入力に対する精度を保証する試験ではない。別環境で利用する際は対応版で再検証する。

~~~sh
OMP_NUM_THREADS=1 python -m unittest tests.test_bias
for seed in 1987 4271 8179 3059 6217 10513; do
    python -m scripts.kpa_bias --seed "$seed"
    python -m scripts.kpa_bias --lower --seed "$seed"
done
~~~

既定のデータ入力は data_v3、出力は out。出力先に同名のJSONがあると停止する。seed間は独立。各seed内では全条件を同一機体で順次実行する。現行版では上記コマンドでどちらの学習も可能。保存記録を厳密に再現する場合は各試験を別の空間で実行し、初回は496c953の版、追加試験は現行版を使う。それぞれの一覧を実行ディレクトリ直下に env.sha256 として配置し、ハッシュを照合してから起動する。ファイルがない場合も学習可能だが source_sha256 は空になり、厳密な照合対象にはならない。

評価用の保留区間は各32,768予測。初期3組は従来の16区間、追加3組はさらに16区間を確保した。後者では追加区間の両側4,096トークンも学習から除いた。取り出した学習系列が区間の切れ目をまたぐことはない。6組の主比較には共通の従来16区間を使い、追加区間は新しい3組だけで別に集計する。以前のモデルは追加区間の本文を学習した可能性がある。公式テスト分割にはアクセスしない。

学習開始後560更新で重み、最適化器、乱数状態を複製。短期分岐の80更新と本線の最後の312更新はどちらも各条件の最大LRの10%まで減衰する。速度には本線の2,500更新だけを含み、別モデルでの予熱、初期化、校正、ハッシュ計算、分岐、評価を除いた。校正時間は予熱後、参照モデルの構築・入力の抽出・バイアス調整を含む。共通初期値の −1.52 は過去の校正値を参考に決定した値で、今回の初期化にKPAの計算も校正データも不要。
