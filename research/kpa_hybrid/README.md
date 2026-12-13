# 12層のうち4層だけKPAにする探索

1台のRTX 5090で、seed 8751、1条件420秒。125M級、WikiText-103、訓練長512。KPAを下位または上位の4層にだけ置き、残る8層にヘッドゲートを使った。両方とも全層のRoPEは16次元。下表のゲートもすべてヘッド別で、64次元は通常の全幅RoPEに相当する。

| 方式 | LR 0.0006の検証PPL | LR 0.001の検証PPL | 選んだLRでの千tok/s |
|---|---:|---:|---:|
| 通常ゲート・64次元 | **41.523** | 42.948 | 97.81 |
| ゲート・16次元 | **42.848** | 42.955 | 97.78 |
| 下位4層KPA | 48.336 | **44.631** | 90.85 |
| 上位4層KPA | 44.040 | **43.614** | 90.85 |

最も良い配置は上位4層。検証NLLは最良のゲートより+0.04913 nat/token高く、[事前条件](PROTOCOL.md)の+0.015以内に届かなかった。RoPEを同じ16次元に限定しても+0.01771。速度は通常ゲートの約93%で、学習量は約3,816万対4,109万トークンだった。

この配置を3 seedに拡大する試験は行わなかった。保留区画と公式テストは未評価。単一seed、短時間、LR 2候補の結果から、他の配置や長時間での挙動は判断できない。

[全8本](mix8751.json) ・ [選択結果](selection.json) ・ [全層の同時間試験](../kpa_tuned/README.md)

~~~bash
python -m scripts.kpa_hybrid --seed 8751 --out results_repro/hybrid
python -m scripts.summarize_kpa_hybrid results_repro/hybrid
python -m scripts.summarize_kpa_hybrid | diff - research/kpa_hybrid/selection.json
~~~
