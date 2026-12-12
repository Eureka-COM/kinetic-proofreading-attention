# Kinetic Proofreading Attention (KPA)

**Kinetic Proofreading Attention: Unifying Abstention and Multi-Stage Geometric Discrimination Beyond Softmax**

- **Author:** Eureka-COM (Independent Researcher) — [GitHub](https://github.com/Eureka-COM) | [X (`@eureka_com7`)](https://x.com/eureka_com7)
- **Paper (PDF):** [`paper/paper_kpa_arxiv.pdf`](./paper/paper_kpa_arxiv.pdf)
- **Paper (LaTeX / Markdown / Japanese Summary):** [`paper/paper_kpa_arxiv.tex`](./paper/paper_kpa_arxiv.tex) | [`paper/paper_kpa_arxiv.md`](./paper/paper_kpa_arxiv.md) | [`paper/paper_kpa_ja.md`](./paper/paper_kpa_ja.md)

---

## Overview

**Kinetic Proofreading Attention (KPA)** replaces exponential Softmax self-attention with a non-exponential, exact iso-parameter rational flux kernel derived from Hopfield–Ninio biochemical kinetic proofreading and Michaelis–Menten enzyme saturation. Partitioning each head's $d_h$ query/key dimensions into an initial binding subspace and $M=3$ sequential proofreading checkpoints ($d_s = d_h / (M+1)$, adding $+864$ scalar rate parameters / $+0.0007\%$ at 125M) unifies native zero-output abstention ($E_{\text{free}, i} \in (0, 1]$) and multi-stage $L_2$ geometric mismatch rejection in a single closed-form attention operator.

## Key Results (123.6M GPT-2 Small, Full WikiText-103 → GSM8K, 41.0M Matched Tokens, All Rows $n=3$ Seeds)

| Model (`125M, n=3`) | Best LR | Params | WT103 Test PPL (↓) | Paired $t, p$ vs. KPA | Forget $\Delta L$ (↓) | GSM8K PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|
| **KPA (`IDEA-104-ISO`)** | `1.5e-3` | 123.55M | **39.02 ± 0.24** | — | 1.866 | **8.29 ± 0.01** |
| `ABL-104-GATE` (Headwise Gate) | `6.0e-4` | 123.66M | 41.75 ± 0.36 | $-8.03,\; p=0.0152$ | **1.701** | 8.73 ± 0.15 |
| `ABL-104-NODIST` ($\gamma_1=0$) | `1.5e-3` | 123.55M | 41.86 ± 0.34 | $-9.89,\; p=0.0101$ | 1.864 | 8.78 ± 0.05 |
| `ABL-104-ELMGATE` (Elem. G1 / Qwen3-Next) | `6.0e-4` | 130.63M | 41.99 ± 0.27 | $-12.27,\; p=0.0066$ | **1.704** | 8.64 ± 0.02 |
| `ABL-104-SINGLE` ($M=1$) | `1.5e-3` | 123.55M | 45.13 ± 0.77 | $-11.98,\; p=0.0069$ | 1.975 | 8.55 ± 0.07 |
| `BASELINE` (Standard Softmax) | `1.0e-3` | 123.55M | 46.07 ± 0.41 | $-19.56,\; p=0.0026$ | 1.924 | 9.00 ± 0.07 |
| `ABL-104-NOABST` (Row-Norm) | `1.5e-3` | 123.55M | 49.11 ± 1.35 | $-12.64,\; p=0.0062$ | 2.130 | 9.48 ± 0.27 |

- **Flash-KPA Triton Kernel ([`lab/flash_kpa.py`](./lab/flash_kpa.py)):** SRAM-tiled fused forward/backward kernel ($O(T)$ HBM). On RTX 5090 (TF32), accelerates single-layer latency by **13.7×** at $T=512$ and **18.1×** at $T=4096$ (**104.6× less VRAM**: `23.5 GB → 224.8 MB`), boosting full 125M training from `10.3k` to `59.5k tok/s` (`5.79×` speedup; `1.72×` slower than cuDNN FlashAttention SDPA) while matching eager IEEE fp32 to `1.34e-7`.

## Honest Scope & Negative Results

KPA's verified empirical advantage is strictly scoped to **iso-parameter, iso-token (data-matched) training in a short-budget regime ($\approx 0.33$ tokens/param at 123.6M)**:
1. **Equal wall-clock time ($n=1$, ~715s on RTX 5090):** KPA loses to cuDNN FlashAttention Softmax and headwise gated Softmax on WT-103 PPL (`39.04` vs. `34.94` / `33.24`), forgetting (`1.86` vs. `1.52` / `1.37`), and 4×–8× zero-shot context extrapolation (`104.9/182.3` vs. `73.3/128.5` / `75.8/122.0`).
2. **Continual-learning forgetting (token-matched):** Elementwise G1 Gated Attention forgets significantly less than KPA (`1.704` vs. `1.866`, $p = 0.0055$).
3. **Noisy synthetic negation (`NegNoisy15%`, $n=3$):** Full KPA underperforms Softmax (`0.3975` vs. `0.5408`, $t = -4.51$), whereas row-normalized KPA (`NOABST`) reaches `0.5877` ($t = +3.31$).
4. **33.5M gate margin & ablation LRs:** At 33.5M, best-vs-best KPA vs. headwise gate is not statistically significant ($p = 0.062$); causal ablations were run at KPA's learning rate only.

## Repository Structure

```text
.
├── lab/
│   ├── flash_kpa.py                  # Fused SRAM-tiled Triton forward/backward kernel
│   ├── model.py                      # Shared RoPE + RMSNorm + SwiGLU decoder
│   ├── plugins/v3_iso_ablations.py   # KPA, Headwise Gate, Elementwise G1 Gate, & 3 ablations
│   ├── tasks_v2.py                   # Diagnostic synthetic arenas (StateTrack, NegNoisy15%, OrderAnagram)
│   └── tasks_v3.py                   # WikiText-103 & GSM8K uint16+zstd loader
├── scripts/
│   ├── prepare_data_v3.py            # Public WikiText-103 & GSM8K GPT-2 BPE tokenizer script
│   ├── bench_flash_kpa.py            # Numerical parity, latency, and VRAM benchmark
│   └── run_flash_kpa_wallclock_and_longctx.py  # 125M equal wall-clock & 4k extrapolation benchmark
├── run_bench_v3.py                   # Full Suite V3 training & deterministic evaluation runner
├── verify_unit.py                    # Causal leak, shape, gradient & smoke-train unit tests
├── results_v3/                       # Raw verified per-seed JSON artifacts (33.5M, 125M, diag, Flash-KPA)
└── paper/
    ├── analyze_and_plot.py           # Reproduces all figures & summary tables directly from results_v3/
    ├── paper_kpa_arxiv.pdf           # Compiled paper PDF
    ├── paper_kpa_arxiv.tex           # LaTeX source
    ├── paper_kpa_arxiv.md            # English Markdown manuscript
    ├── paper_kpa_ja.md               # Japanese summary
    └── figures/                      # High-DPI PNG & PDF figures (fig1–fig5)
```

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Unit tests (causal leak, shape, gradient coverage, CPU smoke run)
python verify_unit.py --ideas BASELINE,IDEA-104-ISO,ABL-104-GATE,ABL-104-ELMGATE,ABL-104-SINGLE,ABL-104-NODIST,ABL-104-NOABST

# 2. Regenerate all tables and figures from verified raw JSONs
python paper/analyze_and_plot.py

# 3. Prepare public WikiText-103 & GSM8K splits (requires tiktoken & pyarrow)
python scripts/prepare_data_v3.py

# 4. Run a 123.6M GPT-2 Small training + GSM8K continual-learning seed (CUDA GPU)
python run_bench_v3.py --scale 125m --idea IDEA-104-ISO --lr 1.5e-3 --seed 42

# 5. Benchmark Flash-KPA Triton kernel (CUDA GPU + Triton)
python scripts/bench_flash_kpa.py
```

## Citation

```bibtex
@misc{eurekacom2026kpa,
  title        = {Kinetic Proofreading Attention: Unifying Abstention and Multi-Stage Geometric Discrimination Beyond Softmax},
  author       = {Eureka-COM},
  year         = {2026},
  howpublished = {\url{https://github.com/Eureka-COM/kinetic-proofreading-attention}}
}
```

## License

MIT License. See [`LICENSE`](./LICENSE).
