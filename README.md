# Kinetic Proofreading Attention (KPA)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25177887.svg)](https://doi.org/10.5281/zenodo.25177887)

**Kinetic Proofreading Attention: Multi-Stage Discrimination, Abstention, and the Cost of Attention**

- **Author:** Eureka-COM (Independent Researcher) — [GitHub](https://github.com/Eureka-COM) | [X (`@eureka_com7`)](https://x.com/eureka_com7)
- **Version 2.0.0 (December 14, 2026)** · [Zenodo preprint and supplements](https://zenodo.org/records/25177887) · [PDF](paper/paper_kpa_revision.pdf) · [LaTeX](paper/paper_kpa_revision.tex) · [Changes and evidence (Japanese)](paper/revision_ja.md)
- **Version 1.0.0 (December 12, 2026)** · [Original Zenodo record](https://doi.org/10.5281/zenodo.25110004) · [PDF](paper/paper_kpa_arxiv.pdf) · [LaTeX](paper/paper_kpa_arxiv.tex) · [Markdown](paper/paper_kpa_arxiv.md) · [Japanese summary](paper/paper_kpa_ja.md)

The revision adds longer training comparisons, a fixed-key separation proof and CPU screening experiments. In the planned 1,500-second trial KPA lost to both standard Softmax and the headwise gate on every seed. In the faster replication the gate again won every pair. The initial joint accuracy and latency gain on digits missed the target in all 20 further partitions.

## Overview

**Kinetic Proofreading Attention (KPA)** replaces exponential Softmax attention weighting with a matched-projection, non-negative rational flux kernel derived from Hopfield–Ninio biochemical kinetic proofreading and Michaelis–Menten enzyme saturation. Partitioning each head's $d_h$ query/key dimensions into an initial binding subspace and $M=3$ sequential proofreading checkpoints ($d_s = d_h / (M+1)$) keeps $W_Q, W_K, W_V, W_O$ identical in size to standard multi-head attention (`+288` scalar rates at 33.5M; `+864` / `+0.0007%` at 125M). Each checkpoint has bounded survival probability $\eta_{ij}^{(m)} \in (0,1)$ and Michaelis–Menten enzyme availability $E_{\text{free}, i} \in (0, 1]$, unifying abstention in the zero-output limit and multi-stage $L_2$ geometric mismatch suppression in one closed-form operator (note: the resulting flux $\phi_{ij} \ge 0$ is bounded by $k_{+,ij}^{(M)} + k_{\text{off},ij}^{(M)}$, not globally by $1$).

For a fixed finite prefix with bounded values, the output approaches zero if $k_{0,ij} S_{ij}^{(M)} \to 0$ for every key. Vanishing survival alone is insufficient when binding rates can grow. The `ISO` suffix in the archived results is an experiment ID. Total parameter counts differ across models.

**Post-paper experiments** · [160M tokens, timed comparisons and kernel measurements](#160m-token-and-1500-second-follow-up)

## Key Results (123.6M GPT-2 Small, Full WikiText-103 → GSM8K, 41.0M Matched Tokens, All Rows $n=3$ Seeds)

| Model (`125M, n=3`) | Best LR | Params | WT103 Test PPL (↓) | Paired $t, p$ vs. KPA (WT103 PPL) | Forget $\Delta L$ (↓) | GSM8K PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|
| **KPA (`IDEA-104-ISO`)** | `1.5e-3` | 123.552M | **39.02 ± 0.24** | — | 1.866 | **8.29 ± 0.01** |
| `ABL-104-GATE` (Headwise Gate) | `6.0e-4` | 123.662M | 41.75 ± 0.36 | $-8.03,\; p=0.0152$ | **1.701** | 8.73 ± 0.15 |
| `ABL-104-NODIST` ($\gamma_1=0$) | `1.5e-3` | 123.552M | 41.86 ± 0.34 | $-9.89,\; p=0.0101$ | 1.864 | 8.78 ± 0.05 |
| `ABL-104-ELMGATE` (Elem. G1 / Qwen3-Next) | `6.0e-4` | 130.629M | 41.99 ± 0.27 | $-12.27,\; p=0.0066$ | **1.704** | 8.64 ± 0.02 |
| `ABL-104-SINGLE` ($M=1$) | `1.5e-3` | 123.551M | 45.13 ± 0.77 | $-11.98,\; p=0.0069$ | 1.975 | 8.55 ± 0.07 |
| `BASELINE` (Standard Softmax) | `1.0e-3` | 123.551M | 46.07 ± 0.41 | $-19.56,\; p=0.0026$ | 1.924 | 9.00 ± 0.07 |
| `ABL-104-NOABST` (Row-Norm) | `1.5e-3` | 123.552M | 49.11 ± 1.35 | $-12.64,\; p=0.0062$ | 2.130 | 9.48 ± 0.27 |

*Note: Paper paired two-tailed $t$-tests ($\mathrm{df}=2$, uncorrected for multiple comparisons) are computed on **test perplexity** (`paper/analyze_and_plot.py`), whereas `results_v3/leaderboard_v3_*.md` computes paired $t$-values on **test cross-entropy loss**.*

- **Flash-KPA Triton Kernel ([`lab/flash_kpa.py`](./lab/flash_kpa.py)):** SRAM-tiled fused forward/backward kernel ($O(T)$ HBM). On RTX 5090:
  - **Numerical parity by mode:** IEEE FP32 matches eager FP32 to `1.34e-7` forward (maximum absolute error ≈ `8.94e-7` over 7 gradients); TF32 Tensor Core forward max abs error is `8.62e-4`; BF16 is `1.20e-3`.
  - **TF32 speed & memory:** Accelerates single-layer fwd+bwd latency by **13.7×** at $T=512$ and **18.1×** at $T=4096$ (**104.6× less VRAM**: `23.51 GB → 224.8 MB` decimal), boosting full 125M training throughput from `10.3k` to `59.5k tok/s` (`5.79×` speedup; `1.72×` slower than PyTorch SDPA) and cutting 2,500-step pretraining wall-clock time by `5.63×` (`4,021.2s → 714.6s`).

## Honest Scope & Negative Results

The paper reports an advantage for **matched-projection, iso-token (data-matched) training in a short-budget regime ($\approx 0.33$ tokens/param at 123.6M)**:
1. **Approximately equal pretraining wall-clock time ($n=1$, 701–715s on RTX 5090):** KPA loses to PyTorch SDPA Softmax and headwise gated Softmax on WT-103 PPL (`39.04` vs. `34.94` / `33.24`), forgetting (`1.863` vs. `1.522` / `1.369`), and 4×–8× zero-shot context extrapolation (`104.9/182.3` vs. `73.3/128.5` / `75.8/122.0`).
2. **Continual-learning forgetting (token-matched):** Elementwise G1 Gated Attention forgets significantly less than KPA (`1.704` vs. `1.866`, $p = 0.0055$).
3. **Noisy synthetic negation (`NegNoisy15%`, $n=3$):** Full KPA significantly underperforms Softmax (`0.3975` vs. `0.5408`, $t = -4.51, p = 0.0459$), whereas row-normalized KPA (`NOABST`) reaches `0.5877` ($t = +3.31, p = 0.0802$ vs. Softmax, n.s.; $t = +9.85, p = 0.0101$ vs. Headwise Gate).
4. **33.5M gate margin & ablation LRs:** At 33.5M, KPA vs. headwise gate is not statistically significant at matched LR `1.8e-3` (`71.39` vs. `73.25`, $p = 0.2501$) or best-vs-best (`68.25` vs. `71.40`, $p = 0.0616$); causal ablations were run at KPA's learning rate only.

## Exploratory follow-up

[Mechanism, context and decoding study (Japanese)](research/kpa_followup/README.md) · [Protocol](research/kpa_followup/PROTOCOL.md) · [Results](research/kpa_followup/summary.json)

In a separate 111k-parameter byte-level CPU study, original KPA trailed standard attention. Multi-stage routing with a fixed position-dependent gain had the lowest mean loss at the training length, but lost that lead at 4× context. These experiments are separate from the published BPE results above.

## GPU kernel follow-up

[RTX 5090 results](research/kpa_gpu/README.md) · [Protocol](research/kpa_gpu/PROTOCOL.md) · [Raw launch tests](research/kpa_gpu/launch.json)

In a separate 125M synthetic training benchmark, the dynamic KPA optimization reached 72.2k vs 57.9k tok/s for the legacy path. The fastest tested TF32 configuration on that GPU can be selected in the V3 LM runner by adding these flags to the KPA training command (replace its backend flag). Published defaults are unchanged.

```bash
--kpa-backend flash --flash-variant reuse --flash-tiles 64 32 64 16 --flash-launch 4 1 4 1
```

The pilot uses 33.5M parameters and 500 updates. The fixed positional gain is an architecture control. See the separate matched-token and approximate matched-time results before interpreting the speed change.

## Paired wall-clock follow-up

[Mechanism and wall-clock report (Japanese)](research/kpa_budget/README.md) · [Protocol](research/kpa_budget/PROTOCOL.md) · [Three-seed results](research/kpa_budget/summary.json)

In a 33.5M factorial study, scaling the output by a constant accounted for a large part of the early improvement. With the same dynamic gain, multi-stage routing reduced test PPL from 197.79 to 193.93. We also measured training at sequence lengths 256, 512 and 2048. The selected kernels improved throughput by 14.7%, 26.2% and 51.2% over legacy on synthetic inputs, with gains of 0.5% to 1.1% over the previous tuned configuration.

On full WikiText-103 with 510 seconds per run and a short per-seed validation search, 125M dynamic KPA had mean test PPL 45.03 versus 43.42 for standard SDPA. The difference changed sign across seeds. This follow-up uses shared initialization and fused QKV projections. The published runs above are unchanged.

## Local kinetic gains

[Local-gain study (Japanese)](research/kpa_local/README.md) · [Protocol](research/kpa_local/PROTOCOL.md) · [Results](research/kpa_local/summary.json)

KPA-NORM uses full causal SDPA with partial RoPE and a kinetic output gain computed once per head and token from query norms. KPA-SELF uses the current key. Only the gain computation has linear work. Select the fused training kernel with `--ideas KPA-NORM --kpa-backend flash` or `--ideas KPA-SELF --kpa-backend flash` in V3 LM mode.

In a separate 125M WikiText-103 comparison at 210 seconds per run, fixed peak LR 0.001 and three seeds, NORM achieved mean test PPL 67.21 versus 74.78 for dynamic KPA and 80.95 for standard SDPA. An additional headwise gated SDPA control reached 69.73. NORM lost to dynamic KPA at matched tokens in the 33.5M screen. Results do not establish a long-budget gain or support replacing the gain in a trained KPA checkpoint.

## Longer training and context controls

[Paired study (Japanese)](research/kpa_depth/README.md) · [Derivation and protocol](research/kpa_depth/PROTOCOL.md) · [Validated results](research/kpa_depth/summary.json)

With 46.14M tokens per 125M model and three new seeds, the initial validation lead of KPA-NORM over standard SDPA disappeared. Mean test PPL was 43.85 for NORM, 42.95 for SDPA, 41.88 for a sigmoid control matching NORM's initial value and slope at a reference query energy, and 39.95 for headwise gated SDPA. Using full RoPE with NORM reduced mean PPL on positions 513–2048 from 180.20 to 72.69, still above 43.77 on the same targets with resets every 512 tokens.

The new optional V3 LM kernels are available with `--ideas KPA-NORM-FULL --kpa-backend flash` or `--ideas KPA-TANGENT --kpa-backend flash`. TANGENT used the eager implementation in the quality study. The subsequent fused implementation improved synthetic end-to-end training throughput by about 3.3% at both lengths on one RTX 5090.

## TANGENT layer placement

[Placement and context study (Japanese)](research/kpa_placement/README.md) · [Protocol](research/kpa_placement/PROTOCOL.md) · [Results](research/kpa_placement/summary.json)

A new five-way 125M study crossed RoPE width and TANGENT placement across three fresh seeds. With TANGENT in all layers, full RoPE reduced mean PPL from 170.07 to 94.49 on positions 513–2048 of uninterrupted test blocks. Keeping TANGENT only in the last four layers raised this to 98.19. Headwise gated SDPA remained best at the training length and with a sliding 512-token read. In V3 LM mode, use `--ideas KPA-TANGENT-FULL-TOP4 --kpa-backend flash` for the combined variant.

The depth and placement studies reused the same test split for hypothesis development. The [independent audit and reanalysis](research/kpa_placement/AUDIT.md) reports per-seed and position-specific effects. Excluding the first 512 updates reduced the full-RoPE throughput difference for top-four placement from 2.18% to 1.17%.

## Separate local and distant reads

[Study and limitations (Japanese)](research/kpa_far/README.md) · [Protocol](research/kpa_far/PROTOCOL.md) · [Results](research/kpa_far/summary.json)

At 33.5M, three ways of adding a distant read in the last two layers improved over local-only attention in all three seeds on a held-out WikiText-103 training suffix. Mean perplexity on positions 257–1024 was 116.84 for local-only attention, 112.50 for kinetic weighting, 111.95 for dot-product attention with kinetic row mass and 112.91 for dot-product attention with a learned scalar per head. Kinetic weighting did not meet the criterion for prioritization. All models failed the separate paired retrieval test with missing keys. A simplified task showed substantial seed sensitivity.

## 160M-token and 1500-second follow-up

[Interactive comparison](research/kpa_tuned/overview.html) · [Rates and budgets](research/kpa_tuned/README.md) · [WSD results](research/kpa_long/README.md) · [Kernel measurements](research/kpa_long/KERNELS.md)

The follow-up uses fresh 123.6M models on WikiText-103 at sequence length 512 and three paired seeds per comparison. Each column below uses the same held-out training interval. These PPLs cannot be compared directly with the paper's test scores. The 1,500-second runs include sampling, transfers, updates and synchronization. The selected peak rates come from 30 shorter validation runs.

| Model | 160M tokens, common peak LR | 160M tokens, selected peak LR | 1,500 seconds, selected peak LR |
|---|---:|---:|---:|
| KPA | **26.35** | 26.50 | 28.73 |
| Softmax (SDPA) | 27.14 | 27.14 | 27.54 |
| Headwise gated Softmax | 26.54 | **26.06** | **26.50** |

KPA beat SDPA on each seed at matched tokens. The gate comparison reversed with the learning rates. A [separate study](research/kpa_rope/README.md) controlled rotary width at a shared peak rate. [Transferring the selected rates to WSD](research/kpa_long/RATES.md) showed that KPA led the gate at 41M tokens and trailed it at 100M and 160M on all three seeds. A [four-layer placement screen](research/kpa_hybrid/README.md) fell short of its validation cutoff.

Two additional timed runs per seed used the same GPUs in a fixed order after the primary trial. Fusing RoPE and the FP32 layout improved throughput by 6.1% and reached 28.31 PPL. Combining BF16 storage with a single backward pass improved throughput by 14.2% to 85.1k tokens/s and reached 27.74 PPL. Its gradient differences and nondeterministic accumulation make it experimental. Neither option changes the default. Continuous full-history evaluation at 2,048 still degrades sharply. Sliding the last 512 keys improved PPL over resetting every 512 tokens for all five primary methods.

### Counterbalanced replication and lower-rate SDPA control

[Four-seed report](research/kpa_balanced/README.md) · [Interactive span comparisons](research/kpa_balanced/comparison.html) · [Lower-rate control](research/kpa_tuned/SOFTMAX.md) · [Joint backward and batch sizes](research/kpa_joint_precision/README.md)

At 160M tokens, reducing the SDPA peak rate from 0.001 to 0.0006 improved its mean held-out PPL from 27.14 to 27.01. Stock KPA at 0.001 still led SDPA on all three seeds (26.35) and trailed the gate at 0.0006 (26.06).

The timed replication rotated the order on four RTX 5090s and evaluated 16 distributed spans. At 1,500 seconds with peak LR 0.001 for both, combined KPA trailed SDPA by 0.0068 nat/token on average with four microbatches of eight sequences. The sign varied across seeds. With one microbatch of 32 sequences, combined KPA reached 93.95k tokens/s and SDPA reached 112.65k. SDPA led on all four seeds by 0.0237 nat/token on average. Each update used 16,384 tokens. The earlier throughput interpolation is sensitive to the points used and cannot establish parity. The lower SDPA rate was tested at equal tokens only.

### Alternatives to evaluating every proofreading stage on every pair

[Five-seed results and comparisons](research/kpa_transport/README.md) · [Equations and OSS sources](research/kpa_transport/DESIGN.md) · [Local Flash-KPA training kernel](research/kpa_transport/BLOCKS.md)

At 512 tokens the one-SDPA surrogate reached 97.3% of standard SDPA training throughput. Its held-out perplexity at 10.49M training tokens was 118.22, compared with 102.45 for the full KPA rule and 131.90 for headwise gated SDPA. Fixing the source terms in the denominator improved the surrogate to 113.68. The study also tests a recurrent FLA implementation at length 8192. These alternatives change the attention rule. The optional adjacent-block kernel keeps the original pair formula but limits the history seen by each query. All are experimental, and the default model is unchanged.

### Local proofreading with three global layers

[Two budgets, retrained controls and longer runs (Japanese)](research/kpa_triad/README.md) · [Interactive comparison](research/kpa_triad/comparison.html) · [Protocol](research/kpa_triad/PROTOCOL.md)

At length 8,192, a 125M-class model with six adjacent-block KPA layers, three FLA linear layers and three global gated SDPA layers trained 13.2% faster than global SDPA on six RTX 5090s (one device per seed). Mean held-out PPL after 180 seconds was 94.53 vs. 148.00. Against a faster direct local gated Softmax implementation at 10.49M tokens, local KPA trained 4.2% slower and reached 139.87 vs. 168.83 PPL in the five-seed replication. Matching the local gates’ initial per-head mean gains to KPA narrowed the gap at 40.96M tokens on three fresh seeds (56.83 vs. 56.96 PPL, one win for KPA). The calibrated gate trained 3.8% faster. These are newly trained architectures. The global layers retain quadratic cost, and these measurements exclude decoding.

### Follow-up on local gate initialization and learning rate

[Six paired seeds and an additional low-rate comparison (Japanese)](research/kpa_bias/README.md) · [Interactive results](research/kpa_bias/comparison.html) · [Protocol](research/kpa_bias/PROTOCOL.md)

The effect of initializing local gate biases at −1.52 reversed with learning rate at 40.96M tokens. Relative to zero initialization this helped in all six seeds at peak LR 0.001 and hurt in all six at 0.0006. In the follow-up at 0.0006, local KPA led the zero-bias local gate at 10.49M tokens (139.60 vs. 162.81 held-out PPL), then trailed at 40.96M (59.61 vs. 53.77). KPA also processed 4.2% fewer tokens per second. All arms used six local layers, three FLA layers and three global gated layers. These comparisons hold training tokens fixed.

### Can proofreading improve memory updates?

[Mechanism tests and research priorities (Japanese)](research/kpa_directions/README.md) · [Interactive comparisons](research/kpa_directions/comparison.html) · [Protocols](research/kpa_directions/PROTOCOL.md)

In synthetic CPU tests, neither original nor cyclically averaged KPA flux met the criteria for routing writes to similar keys. At 8,192 keys, exact top-four pruning still required an estimated 84.35% of key coordinates with 32-key tiles. Independent observations helped a simple field-wise check reject confusing lookups, but the benefit fell sharply with correlated errors. These are untrained mechanism tests. They do not measure language-model quality or GPU speed.

### When can KPA separate keys with identical dot products?

[Construction, proof and counterexamples (Japanese)](research/kpa_contrast/README.md) · [Interactive comparison](research/kpa_contrast/comparison.html) · [Protocol](research/kpa_contrast/PROTOCOL.md)

On a constructed two-choice task with fixed representations, every single affine key score gives the intended candidate 50% average preference across four sign combinations. Initial KPA prefers it in all four. A simple minimum-similarity score also solves the task. Mixing the feature groups by an orthogonal rotation largely removes the noisy advantage. In a separate handwritten-digit check, KPA did not beat dot-product Softmax. The separation concerns scoring under a particular feature structure, not Softmax normalization in general.

### Can single-query attention win on latency and accuracy together?

[CPU measurements and limits (Japanese)](research/kpa_screen/README.md) · [Interactive results](research/kpa_screen/comparison.html) · [Protocol](research/kpa_screen/PROTOCOL.md)

A modified KPA with a binding threshold and sharpened relative weights beat dense dot-product Softmax on both metrics in a constructed multi-attribute task. The same screen made dot-product Softmax equally fast, and a minimum-similarity control solved the task. On handwritten digits the joint target was not met. These are isolated, single-thread CPU reads over a resident bank of 2,048 keys.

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
├── run_bench_v2.py                   # Synthetic arena training/eval loop used by --mode diag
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

# 1. Unit tests (causal leak, shape, full gradient coverage, CPU smoke run)
python verify_unit.py --ideas BASELINE,IDEA-104-ISO,ABL-104-GATE,ABL-104-ELMGATE,ABL-104-SINGLE,ABL-104-NODIST,ABL-104-NOABST

# 2. Regenerate all tables and figures from verified raw JSONs
python paper/analyze_and_plot.py

# 3. Prepare public WikiText-103 & GSM8K splits (GPT-2 BPE uint16 + zstd)
python scripts/prepare_data_v3.py

# 4. Run the 123.6M Table 2 eager configuration for seed 42 (outputs to results_repro/ so results_v3/ is not overwritten)
python run_bench_v3.py --mode lm_cl --scale 125m --ideas IDEA-104-ISO --lrs 1.5e-3 --seeds 42 \
  --wt-train-file wt103_train.bin.zst --batch-size 8 --grad-accum 4 --steps-lm 2500 --steps-cl 300 \
  --kpa-backend eager --out-dir results_repro
# (Use --kpa-backend flash when Triton + CUDA GPU are installed.)

# 5. Reproduce 3-seed synthetic diagnostic arenas (StateTrack, NegNoisy15%, OrderAnagram)
python run_bench_v3.py --mode diag --scale diag \
  --ideas IDEA-104-ISO,BASELINE,ABL-104-GATE,ABL-104-NOABST,ABL-104-NODIST,ABL-104-SINGLE \
  --lrs 8e-4 --seeds 42,137,2026 --batch-size 16 --out-dir results_repro
# Check steps_done for each arena (800 / 600 / 600). Each has a 240-second training cap.

# 6. Benchmark Flash-KPA Triton kernel & approximate wall-clock parity / 4k extrapolation (CUDA GPU + Triton)
python scripts/bench_flash_kpa.py --out-dir results_repro
python scripts/run_flash_kpa_wallclock_and_longctx.py --out-dir results_repro
```

Training and benchmark commands default to `results_repro/`. Figure generation reads the archived `results_v3/` data. The wall-clock script estimates step counts using RTX 5090 throughput, so compare the recorded times on your hardware. The archived SDPA runs do not identify the selected CUDA kernel.

## Citation

```bibtex
@misc{eurekacom2026kpa,
  title        = {Kinetic Proofreading Attention: Multi-Stage Discrimination, Abstention, and the Cost of Attention},
  version      = {2.0.0},
  author       = {Eureka-COM},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25177887},
  url          = {https://doi.org/10.5281/zenodo.25177887}
}
```

## License

The Zenodo preprint is CC BY 4.0. Repository code uses the MIT License. See [`LICENSE`](./LICENSE).
