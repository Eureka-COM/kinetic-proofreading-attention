# Kinetic Proofreading Attention: Unifying Abstention and Multi-Stage Geometric Discrimination Beyond Softmax

**Author:** Eureka-COM (Independent Researcher)  
**Links:** GitHub [`github.com/Eureka-COM`](https://github.com/Eureka-COM) | X [`@eureka_com7`](https://x.com/eureka_com7)  
**Date:** December 12, 2026

---

## Abstract

Standard Softmax self-attention suffers from two structural limitations recently identified in large language models: (i) *inability to abstain*, because weights must sum to one (inducing attention sinks), and (ii) *lack of noise filtering*, because linear value averaging propagates false-positive dot-product matches. Recent remedies—such as query-controlled SDPA output gating (Qiu et al., NeurIPS 2025; adopted in Qwen3-Next) and post-hoc value gating (Wang, 2026)—patch these gaps externally while retaining exponential Softmax normalization.

We introduce **Kinetic Proofreading Attention (KPA)**, a matched-projection attention kernel without exponential Softmax weighting, derived from Hopfield–Ninio biochemical kinetic proofreading (Hopfield, 1974; Ninio, 1975). By partitioning each attention head's query/key dimension $d_h$ into an initial association subspace and $M=3$ sequential proofreading checkpoints ($d_s = d_h / (M+1)$, adding $+864$ scalar rate parameters / $+0.0007\%$ at 125M), KPA replaces Softmax with a non-negative steady-state rational flux: each candidate key must survive $M$ multiplicative stages governed by an $L_2$ geometric dissociation off-rate $k_{\text{off}}^{(m)} = \gamma_0^{(m)} + \gamma_1^{(m)} \|q_i^{(m)} - k_j^{(m)}\|^2 / d_s$ (with bounded stage survival probabilities $\eta_{ij}^{(m)} \in (0, 1)$), regulated by a Michaelis–Menten free-enzyme abstention factor $E_{\text{free}, i} \in (0, 1]$.

Across controlled, multi-seed ($n=3$) public language modeling and continual learning benchmarks (**WikiText-103 $\to$ GSM8K**, GPT-2 BPE, deterministic full-split evaluation):
- At **33.5M parameters**, KPA achieves **68.25 ± 1.10** WikiText-103 test perplexity vs. **79.91 ± 0.83** for standard Softmax ($-11.66$ PPL / $-14.6\%$, paired $t = -42.09, p = 0.0006$). Against headwise Query-Gated Softmax, KPA's margin is **not significant** at matched learning rate `1.8e-3` (`71.39 ± 1.38` vs. `73.25 ± 1.25`, $t = -1.60, p = 0.2501$), matches the gate's optimal `1.2e-3` (`71.39` vs. `71.40 ± 0.33`, $p = 0.9908$), and remains non-significant best-vs-best (`68.25` vs. `71.40`, $t = -3.84, p = 0.0616$; $p = 0.0227$ at `2.4e-3`), while improving GSM8K transfer perplexity from **11.87** to **10.59**.
- At **123.6M parameters (GPT-2 Small, full 118M-token WikiText-103 $\to$ GSM8K, all main controls & ablations $n=3$)**, under **matched 41.0M training tokens**, KPA achieves **39.02 ± 0.24** test perplexity vs. **46.07 ± 0.41** for LR-tuned Standard Softmax (verified peak `1.0e-3` across `6e-4, 1.0e-3, 1.5e-3` $\times 3$ seeds; $-7.05$ PPL / $-15.3\%$, paired $t = -19.56, p = 0.0026$), **41.75 ± 0.36** for headwise Query-Gated Softmax (`6e-4`, $-2.73$ PPL, $t = -8.03, p = 0.0152$), and **41.99 ± 0.27** for elementwise G1 Gated Attention (`ABL-104-ELMGATE`, Qiu et al. NeurIPS 2025 strongest variant with $+7.08\text{M}$ more parameters at `130.63M`; $-2.97$ PPL / $-7.1\%$, $t = -12.27, p = 0.0066$). KPA also achieves the best token-matched GSM8K transfer (**8.29 ± 0.01** vs. **9.00 ± 0.07** baseline, $p = 0.0035$; vs. **8.64 ± 0.02** elementwise gate, $p = 0.0020$), while elementwise G1 gate achieves significantly lower continual-learning forgetting (**1.704 ± 0.057** vs. KPA **1.866 ± 0.068**, $p = 0.0055$).
- 3-seed causal ablations at 123.6M (trained at KPA's learning rate only) show that removing each of the three biophysical ingredients significantly degrades KPA—multi-stage cascade ($M=3$ vs. $M=1$: `45.13 ± 0.77`, $p = 0.0069$), $L_2$ distance-dependent dissociation ($\gamma_1 = 0$: `41.86 ± 0.34`, $p = 0.0101$), and Michaelis–Menten abstention (row-normalized: `49.11 ± 1.35`, $p = 0.0062$).
- **Hardware-aware Flash-KPA Triton kernel & honest wall-clock / extrapolation limits:** Exploiting KPA's purely additive Michaelis–Menten denominator, we implement **Flash-KPA**, an SRAM-tiled fused Triton forward/backward kernel ($O(T)$ HBM). On an RTX 5090, IEEE fp32 Flash-KPA matches eager fp32 to $1.34\times 10^{-7}$ (TF32 forward max abs error is $8.62\times 10^{-4}$; BF16 is $1.20\times 10^{-3}$). In TF32 mode, Flash-KPA accelerates single-layer latency by $13.7\times$ at $T=512$ and $18.1\times$ at $T=4096$ ($104.6\times$ less VRAM: $23.51\,\text{GB}\to 224.8\,\text{MB}$ decimal), and boosts 125M end-to-end training throughput from `10.3k` to `59.5k tok/s` ($5.79\times$ speedup, $1.72\times$ slower than cuDNN FlashAttention SDPA), completing 2,500 pretraining steps in 11.9 min ($5.63\times$ faster than eager pretraining, reaching `39.04` test PPL). **Important negative results:** Under *approximately equal pretraining wall-clock time* (701–715s on RTX 5090, $n=1$), KPA loses to both Standard Softmax and headwise Query-Gated Softmax on WikiText-103 PPL (`39.04` vs. `34.94` / `33.24`), continual-learning forgetting (`1.863` vs. `1.522` / `1.369`), 4×–8× zero-shot context extrapolation (`104.9/182.3` vs. `73.3/128.5` / `75.8/122.0`), and loses to Query-Gated Softmax on GSM8K (`8.335` vs. `8.126`; single-seed difference of `0.055` PPL vs. Softmax `8.390`, no $n=1$ variance estimate). On 3-seed short synthetic noisy negation (`NegNoisy15%`), full KPA also significantly underperforms Softmax (`0.3975` vs. `0.5408`, $t=-4.51, p=0.0459$). Our claims are therefore strictly scoped to **matched-projection, iso-token (data-matched) language modeling in a short-budget regime**.

---

## 1. Introduction

Scaled dot-product Softmax attention (Vaswani et al., 2017) remains the core routing primitive of modern autoregressive language models. Yet recent mechanistic analyses expose two tightly coupled structural pathologies inherent to exponential simplex normalization:

1. **Forced allocation (no abstention):** Because $\sum_{j \le i} \alpha_{ij} = 1$, a head whose query finds no relevant key in the prefix must still allocate 100% of its probability mass, forcing models to designate "attention sinks" (typically the initial token) to dump unwanted weight (Xiao et al., 2024).
2. **Linear interference propagation (no noise filtering):** Because Softmax depends on a single scalar inner product $q_i^\top k_j / \sqrt{d_h}$ followed by linear value averaging, spurious dot-product alignments caused by feature superposition pass interference into the residual stream as faithfully as true signal (Wang, 2026).

Recent architectural interventions address these gaps by augmenting Softmax externally: **Gated Attention** (Qiu et al., 2025, NeurIPS 2025; deployed in Qwen3-Next) inserts a query-dependent head-specific sigmoid gate after SDPA output; **Softpick** (Zuhri et al., 2026, ACL Findings) rectifies Softmax to permit zero-sum abstention; and **Abstention and Noise Filtering** (Wang, 2026) decouples abstention (sink logit / query gate) from value-pathway filtering. While effective, these methods retain the exponential Softmax kernel and patch its pathologies via post-hoc gating.

We ask a more fundamental question: **Can a single, non-exponential physical mechanism replace Softmax altogether to provide both abstention and multi-stage noise rejection from first principles—without adding parameters?**

In molecular biology, enzymes achieve error rates orders of magnitude below thermodynamic equilibrium bounds through **kinetic proofreading** (Hopfield, 1974; Ninio, 1975): rather than committing after a single binding check, a substrate-enzyme complex must traverse $M$ irreversible, energy-driven intermediate checkpoints, dissociating irreversibly at any checkpoint where geometric mismatch yields a high off-rate $k_{\text{off}}$. Meanwhile, finite enzyme concentration naturally induces **Michaelis–Menten saturation**: when no high-affinity substrate binds, the enzyme remains in its free unbound state $E_{\text{free}} \approx 1$ and produces near-zero catalytic output—*native abstention*.

Translating this steady-state kinetics into a differentiable causal attention layer yields **Kinetic Proofreading Attention (KPA)**:
- **Matched-projection design:** Each head splits $d_h$ into $(1 + M)$ subspaces of width $d_s = d_h / (1 + M)$ (for $M=3, d_h=64 \Rightarrow d_s=16$), preserving the exact $W_Q, W_K, W_V, W_O$ projection sizes of standard multi-head attention ($+288$ scalar rate parameters at 33.5M; $+864$ at 125M, or $+0.0007\%$).
- **Unified abstention and multi-checkpoint geometric discrimination:** Instead of exponential Softmax weighting $\exp(q_i^\top k_j / \sqrt{d_h}) / \sum \exp$, KPA computes a non-negative steady-state catalytic flux $\phi_{ij} = E_{\text{free}, i} \, k_{0,ij} \prod_{m=1}^{M} \eta_{ij}^{(m)} \ge 0$ (using `softplus` solely as a smooth positive activation), where each bounded stage survival probability $\eta_{ij}^{(m)} = k_{+,ij}^{(m)} / (k_{+,ij}^{(m)} + \gamma_0^{(m)} + \gamma_1^{(m)} \|q_i^{(m)} - k_j^{(m)}\|^2 / d_s) \in (0, 1)$ suppresses false positives whose $L_2$ geometric mismatch is large at *any* checkpoint.
- **Empirical high-learning-rate stability:** Empirically, KPA trains stably at learning rates where both Standard Softmax and Query-Gated Softmax degrade ($2.4\text{--}3.0\times 10^{-3}$ at 33.5M; $1.5\times 10^{-3}$ at 123.6M), plausibly aided by replacing exponential attention weights with softplus/rational factors and multiplicative checkpoint damping (though $\phi_{ij}$ itself is not bounded above by $1$; see Section 3.3).

---

## 2. Related Work

- **Attention Sinks & Gated / Rectified Softmax:** Xiao et al. (2024) identified attention sinks in streaming LLMs. Qiu et al. (2025, NeurIPS) demonstrated across 1.7B dense and 15B MoE models (and Qwen3-Next) that applying a query-dependent sigmoid gate after SDPA eliminates attention sinks, improves training stability, and lowers pretraining loss. Zuhri et al. (2026, ACL Findings) proposed Softpick, a rectified Softmax allowing zero attention mass. Wang (2026, `arXiv:2609.22005`) unified these gains into two missing primitives—*abstention* and *noise filtering*—measured from 10M to 350M parameters. We evaluate both a headwise SDPA output gate (`ABL-104-GATE`) and the stronger elementwise G1 SDPA output gate (`ABL-104-ELMGATE`, Qiu et al. / Qwen3-Next); at 123.6M, KPA achieves statistically significant WT-103 and GSM8K perplexity gains over both ($p = 0.0152$ and $p = 0.0066$ on WT-103), whereas at 33.5M the best-vs-best margin over the headwise gate is not statistically significant ($p = 0.0616$).
- **Biophysical Kinetic Proofreading:** Introduced independently by Hopfield (1974) and Ninio (1975) to explain error suppression in DNA replication and protein synthesis, kinetic proofreading achieves error amplification scaling exponentially with checkpoint depth ($f_M \propto f_0^M$; see also recent thermodynamic depth bounds in `arXiv:2608.25748`). To our knowledge after systematic multi-engine literature audits across arXiv, OpenAlex, ACL Anthology, and NeurIPS proceedings, KPA is the first work to formulate Hopfield–Ninio multi-stage dissociation kinetics and Michaelis–Menten enzyme-saturation equilibrium as a matched-projection replacement for Softmax attention in autoregressive Transformers.
- **Non-Softmax & Distance-Based Attention:** Prior alternatives include linear/kernel attention (Katharopoulos et al., 2020), ReLU/squared-ReLU attention, and $L_2$ distance attention (Kim et al., 2021). Unlike single-stage kernel or $L_2$ attention, our ablations show that neither single-stage rational attention (`ABL-104-SINGLE`, $M=1$) nor multi-stage attention without $L_2$ dissociation (`ABL-104-NODIST`, $\gamma_1=0$) nor row-normalized multi-stage attention without Michaelis–Menten abstention (`ABL-104-NOABST`) reproduces KPA's performance.

---

## 3. Kinetic Proofreading Attention (KPA)

### 3.1 Iso-Parameter Subspace Partitioning

Consider an input sequence $X \in \mathbb{R}^{B \times T \times D}$ with $H$ heads and head dimension $d_h = D / H$. For $M$ proofreading stages (default $M=3$), we choose subspace dimension $d_s = d_h / (1 + M)$ (requiring $(1+M) \mid d_h$; for standard $d_h = 64$, $d_s = 16$). We project $X$ using standard bias-free linear maps $W_Q, W_K, W_V, W_O \in \mathbb{R}^{D \times D}$—identical in parameter count to standard multi-head attention—and reshape queries and keys per head $h$ into one association slot and $M$ proofreading slots:

$$
Q^{(0)}, Q^{(1)}, \dots, Q^{(M)} \in \mathbb{R}^{T \times d_s}, \qquad K^{(0)}, K^{(1)}, \dots, K^{(M)} \in \mathbb{R}^{T \times d_s}, \qquad V \in \mathbb{R}^{T \times d_h}.
$$

Rotary Positional Embeddings (RoPE; Su et al., 2024) are applied to the initial association pair $(Q^{(0)}, K^{(0)})$ so that primary binding encodes relative position, while the $M$ subsequent checkpoints operate directly on content geometry.

### 3.2 Steady-State Proofreading Kinetics

For causal pair $(i, j)$ with $j \le i$ (masked to $0$ for $j > i$), the initial enzyme-substrate association rate is:

$$
k_{0,ij} = \operatorname{softplus}\!\left(\frac{\langle q_i^{(0)}, k_j^{(0)} \rangle}{\sqrt{d_s}}\right) \cdot \mathbb{I}[j \le i].
$$

At each proofreading stage $m \in \{1, \dots, M\}$, candidate pair $(i, j)$ undergoes a forward catalytic transition rate $k_{+,ij}^{(m)}$ competing against an irreversible geometric dissociation off-rate $k_{\text{off},ij}^{(m)}$:

$$
k_{+,ij}^{(m)} = \operatorname{softplus}\!\left(\frac{\langle q_i^{(m)}, k_j^{(m)} \rangle}{\sqrt{d_s}}\right) + \epsilon_+, \qquad
k_{\text{off},ij}^{(m)} = \gamma_0^{(m)} + \gamma_1^{(m)} \frac{\|q_i^{(m)} - k_j^{(m)}\|_2^2}{d_s},
$$

where $\epsilon_+ = 10^{-4}$, $\gamma_0^{(m)} = \operatorname{softplus}(\tilde{\gamma}_0^{(m)}) + 10^{-3} > 0$, and $\gamma_1^{(m)} = \operatorname{softplus}(\tilde{\gamma}_1^{(m)}) \ge 0$ are learnable per-head, per-stage scalar parameters (only $2HM$ scalars per layer: $36$ per layer at 33M, $72$ per layer at 125M).

The single-stage survival probability and cumulative $m$-stage survival probability are:

$$
\eta_{ij}^{(m)} = \frac{k_{+,ij}^{(m)}}{k_{+,ij}^{(m)} + k_{\text{off},ij}^{(m)}} \in (0, 1), \qquad
S_{ij}^{(m)} = \prod_{r=1}^{m} \eta_{ij}^{(r)}.
$$

Solving the exact Michaelis–Menten steady-state conservation law over the free enzyme state $E_{\text{free}, i}$ and all intermediate bound complexes $C_{ij}^{(1)}, \dots, C_{ij}^{(M)}$ yields the intermediate occupancy load $L_{ij}$, free enzyme fraction $E_{\text{free}, i}$, and final catalytic attention weight $\phi_{ij}$:

$$
L_{ij} = \sum_{m=1}^{M} \frac{S_{ij}^{(m)}}{k_{+,ij}^{(m)} + k_{\text{off},ij}^{(m)}}, \qquad
E_{\text{free}, i} = \frac{1}{1 + \sum_{j \le i} k_{0,ij} L_{ij}} \in (0, 1], \qquad
\phi_{ij} = E_{\text{free}, i} \, k_{0,ij} \, S_{ij}^{(M)}.
$$

The head output is $O_i = \sum_{j \le i} \phi_{ij} v_j$, concatenated across heads and projected via $W_O$.

### 3.3 Key Theoretical Properties & Memory-Efficient Execution

1. **Native Abstention without Sinks:** When no past key binds at stage 0 ($k_{0,ij} \to 0$ for all $j \le i$), $E_{\text{free}, i} \to 1$ and $\sum_{j \le i} \phi_{ij} \to 0$. Even when early binding creates intermediate occupancy ($E_{\text{free}, i} < 1$), if later proofreading checkpoints reject all candidates ($S_{ij}^{(M)} \to 0$), then $\phi_{ij} = E_{\text{free},i} k_{0,ij} S_{ij}^{(M)} \to 0$: the head naturally outputs zero without needing an attention sink token or an external sigmoid gate.
2. **Multiplicative Geometric Discrimination:** Even if a distractor key achieves a moderately high inner product at stage $0$, a single geometric mismatch $\|q_i^{(m)} - k_j^{(m)}\|^2 \gg d_s$ at any checkpoint $m \in \{1,\dots,M\}$ drives $\eta_{ij}^{(m)} \to 0$, multiplicatively suppressing $S_{ij}^{(M)}$ while still accounting for transient complex occupancy in $L_{ij}$.
3. **Exact Flux Bound (Not Globally $\le 1$):** While $\eta_{ij}^{(m)} \in (0, 1)$, $S_{ij}^{(M)} \in (0, 1)$, and $E_{\text{free}, i} \in (0, 1]$ are strictly bounded, the resulting catalytic flux $\phi_{ij} \ge 0$ is **not** bounded above by $1$: because $L_{ij} \ge S_{ij}^{(M)} / (k_{+,ij}^{(M)} + k_{\text{off},ij}^{(M)})$, the exact upper bound is $\phi_{ij} < S_{ij}^{(M)} / L_{ij} \le k_{+,ij}^{(M)} + k_{\text{off},ij}^{(M)}$, which grows polynomially (not exponentially) with query/key norms. Internally, `softplus(x) = log(1 + exp(x))` is used only as a smooth positive rate activation (implemented with `tl.exp` for $x \le 20$ and linear identity for $x > 20$ in `lab/flash_kpa.py`).
4. **Low-VRAM Execution:** Computing the $M=3$ stage product iteratively inside a single-stage loop combined with non-reentrant activation checkpointing for $T \ge 384$ keeps eager 125M peak VRAM at **7,523 MiB (7.35 GiB; 7.89 GB decimal)**, compared to standard FlashAttention's **6,553 MiB (6.40 GiB; 6.87 GB decimal)** in `run_bench_v3.py`.

---

## 4. Experimental Protocol & Systematic Screening

### 4.1 Upstream Funnel (200 Ideas $\to$ 1 Scale-Verified Winner)

KPA (`IDEA-104`) emerged from an auditable, multi-stage research funnel starting from 200 physics- and biology-inspired LLM architecture proposals (Batch 2):
1. **Automated & Manual Prior-Art Audit:** Filtering by novelty/validity criteria yielded 36 clean candidates; independent multi-engine searches (OpenAlex + 3 unrestricted `rustxng` rounds + direct paper verification) eliminated exact/near prior art and Batch 1 duplicates, leaving **9 unique prior-art-cleared (GREEN) candidates**.
2. **Suite V2 Screening (6 Specialty Arenas, 5M scale, 10 models on RTX 3060):** Across LM, 8-pair associative recall, continual learning forgetting, state tracking, noisy negation, and anagram order, three candidates outperformed the standard Transformer baseline: `IDEA-104` (Kinetic Proofreading Attention; #1 in LM, Recall-8, and State Tracking `+14.8pt`), `IDEA-020` (Quantum Darwinism GQA; $-41\%$ forgetting at $-11.2\%$ params), and `IDEA-130` (Stackelberg Bilevel Block; $-48\%$ forgetting).
3. **Suite V3 Iso-Parameter & Public-Data Elimination (33.5M $\to$ 123.6M):** To eliminate toy-scale and parameter-inflation artifacts, all three V2 winners were re-engineered for strict iso-parameter parity and benchmarked against dedicated causal ablations on public datasets. At 33.5M on WikiText-103, **both `IDEA-020` (`82.58 ± 3.00` vs. baseline `79.91 ± 0.83`) and `IDEA-130-ISO` (`80.24 ± 2.09`) failed to beat the baseline** and were cleanly eliminated from 125M promotion. Only **`IDEA-104-ISO` (KPA)** passed—and dominated every control.

### 4.2 Suite V3 Benchmark Specification

All models share an identical pre-norm RoPE + RMSNorm + SwiGLU decoder backbone and GPT-2 BPE tokenizer (`vocab=50,257`), differing *only* in the attention module:
- **33.5M Scale:** $d_{\text{model}}=384, L=8, H=6, d_{\text{ff}}=1024, T=256$ (`33.46M` params). Phase A trains for 2,500 steps (`eff_batch=8,192` tokens, `20.48M` tokens total) on WikiText-103 (`wt103_train_30m`); Phase B performs 400 steps of continual fine-tuning on GSM8K (`cl_lr = 0.5 * lr`) to measure downstream math transfer (`GSM8K Test PPL`) and catastrophic forgetting (`Forget ΔLoss` on WikiText-103 test).
- **123.6M Scale (GPT-2 Small):** $d_{\text{model}}=768, L=12, H=12, d_{\text{ff}}=2048, T=512$ (`123.55M` params). Phase A trains for 2,500 steps (`eff_batch=16,384` tokens, `40.96M` tokens) on full WikiText-103 (`118M` tokens); Phase B runs 300 steps on GSM8K.
- **Deterministic Full-Split Evaluation & Statistical Rigor:** Final validation and test perplexity are evaluated over the *entire* official WikiText-103 val/test and GSM8K test splits (zero sampling noise; intermediate training curves in Figure 3 use the first 256 validation windows). All headline comparisons use $n=3$ paired seeds (`{42, 137, 2026}`) with exact two-tailed paired $t$-tests ($\text{df}=2$, uncorrected for multiple comparisons) on test perplexity. Each model's primary learning rate is selected by mean WikiText-103 *validation* perplexity among all $n=3$ configurations (identical under test perplexity; single-seed pilots such as 33.5M KPA `3.6e-3` are excluded from selection), while Tables 1 and 2 also report secondary learning rates for completeness. The 123.6M budget (`40.96M` tokens, $\approx 0.33$ tokens per parameter) is far below compute-optimal training; conclusions are limited to this short-budget regime.

### 4.3 Causal Ablation Suite (Matched-Projection Controls)

| Model ID | Exact Mechanism Tested | Params (33M / 125M) |
| :--- | :--- | :---: |
| **`BASELINE`** | Standard RoPE + FlashAttention Softmax | 33.461M / 123.551M |
| **`ABL-104-GATE`** | Standard Softmax + Query-Controlled Headwise SDPA Output Sigmoid Gate | 33.479M / 123.662M |
| **`ABL-104-ELMGATE`** | Standard Softmax + Query-Controlled Elementwise G1 SDPA Output Gate (Qiu et al., NeurIPS 2025 / Qwen3-Next; 125M) | — / 130.629M |
| **`ABL-104-SINGLE`** | Single-stage rational proofreading ($M=1, d_s=d_h/2$), testing multi-stage cascade | 33.461M / 123.551M |
| **`ABL-104-NODIST`** | Multi-stage ($M=3$) with constant off-rate only ($\gamma_1=0$), testing $L_2$ geometric dissociation | 33.461M / 123.552M |
| **`ABL-104-NOABST`** | Multi-stage ($M=3$) + $L_2$ dissociation, row-normalized ($\sum_j \phi_{ij}=1$), testing $E_{\text{free}}$ abstention | 33.461M / 123.552M |
| **`IDEA-104-ISO` (KPA)** | **Full KPA** ($M=3$ + $L_2$ geometric dissociation + Michaelis–Menten $E_{\text{free}}$ abstention; $+288 / +864$ scalars) | **33.461M / 123.552M** |

---

## 5. Experimental Results

### 5.1 33.5M Scale: Complete Causal Decomposition & Learning-Rate Stability

Table 1 reports all verified 33.5M results across matched learning rate (`1.8e-3`) and per-model optimal learning rates (verified on both sides of the peak).

| Model | LR | $n$ | Params | WT103 Test PPL (↓) | Paired $t, p$ vs. BASE | Paired $t, p$ vs. GATE* | EffRank (↑) | Forget $\Delta L$ (↓) | GSM8K PPL (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IDEA-104-ISO` (KPA, Best)** | **`3.0e-3`** | **3** | **33.46M** | **68.25 ± 1.10** | **$t=-42.09, p=0.0006$** | $t=-3.84, p=0.0616$ | 62.48 ± 2.46 | 2.600 ± 0.051 | **10.59 ± 0.21** |
| **`IDEA-104-ISO` (KPA)** | **`2.4e-3`** | **3** | **33.46M** | **69.78 ± 0.70** | **$t=-11.59, p=0.0074$** | **$t=-6.53, p=0.0227$** | 66.50 ± 1.91 | 2.639 ± 0.166 | 10.79 ± 0.08 |
| `IDEA-104-ISO` (KPA, Matched) | `1.8e-3` | 3 | 33.46M | 71.39 ± 1.38 | $t=-11.63, p=0.0073$ | $t=-0.01, p=0.9908$ | **69.62 ± 1.41** | 2.619 ± 0.104 | 11.00 ± 0.26 |
| `ABL-104-GATE` (Headwise Gate, Best)* | `1.2e-3` | 3 | 33.48M | 71.40 ± 0.33 | $t=-13.41, p=0.0055$ | — | 69.19 ± 0.88 | **2.272 ± 0.051** | 11.28 ± 0.05 |
| `ABL-104-GATE` (Matched) | `1.8e-3` | 3 | 33.48M | 73.25 ± 1.25 | $t=-5.60, p=0.0304$ | — | 67.30 ± 0.93 | 2.579 ± 0.054 | 11.48 ± 0.15 |
| `ABL-104-GATE` (High LR) | `2.4e-3` | 3 | 33.48M | 79.22 ± 0.95 | $t=-0.97, p=0.4339$ | — | 61.77 ± 1.17 | 2.752 ± 0.126 | 12.25 ± 0.14 |
| `ABL-104-SINGLE` ($M=1$) | `1.8e-3` | 3 | 33.46M | 76.92 ± 1.43 | $t=-2.67, p=0.1164$ | $t=+6.23, p=0.0248$ | 61.69 ± 0.91 | 2.469 ± 0.044 | 10.95 ± 0.26 |
| `ABL-104-NODIST` ($\gamma_1=0$) | `1.8e-3` | 3 | 33.46M | 77.06 ± 1.24 | $t=-2.55, p=0.1254$ | $t=+10.69, p=0.0086$ | 65.31 ± 0.83 | 2.498 ± 0.019 | 12.61 ± 0.18 |
| **`BASELINE` (Standard, Best)** | **`1.8e-3`** | **3** | **33.46M** | **79.91 ± 0.83** | **—** | $t=+13.41, p=0.0055$ | 63.27 ± 1.53 | 2.607 ± 0.190 | 11.87 ± 0.21 |
| `ABL-104-NOABST` (Row-Norm) | `1.8e-3` | 3 | 33.46M | 83.23 ± 0.85 | $t=+3.89, p=0.0602$ | $t=+21.85, p=0.0021$ | 61.84 ± 1.65 | 2.645 ± 0.129 | 12.26 ± 0.09 |
| *Eliminated V2 Candidates (33M)* | | | | | | | | | |
| `IDEA-130-ISO` (Stackelberg) | `1.8e-3` | 3 | 33.56M | 80.24 ± 2.09 | $t=+0.23, p=0.8364$ | — | 64.59 ± 0.65 | 2.619 ± 0.033 | 11.94 ± 0.30 |
| `IDEA-020` (Quantum Darwinism) | `1.8e-3` | 3 | 31.89M | 82.58 ± 3.00 | $t=+1.22, p=0.3468$ | — | 61.54 ± 0.96 | 2.774 ± 0.069 | 12.22 ± 0.39 |

*\*Note: `vs. GATE*` compares against `ABL-104-GATE` at its verified optimal 33M learning rate (`1.2e-3`; lower `9.0e-4` degrades to `74.33` and higher `1.8e-3` degrades to `73.25`). For `IDEA-104-ISO`, `3.6e-3` (`s=42`) yields `67.76` vs. `3.0e-3` (`s=42`) `67.01`, confirming `3.0e-3` as the peak.*

![Learning Rate Stability at 33.5M](figures/fig1_lr_stability_33m.png)
![Causal Ablation Decomposition at 33.5M](figures/fig2_causal_ablation_33m.png)

Key takeaways at 33.5M:
1. **Every single component of KPA is causally necessary:** At matched `lr=1.8e-3`, removing Michaelis–Menten abstention (`ABL-104-NOABST`) degrades PPL from `71.39` to `83.23` (worse than Softmax `79.91`!); removing $L_2$ geometric dissociation (`ABL-104-NODIST`) loses 67% of the LM gain (`77.06`) and *all* GSM8K transfer gain (`12.61`, worse than baseline `11.87`); collapsing to single-stage $M=1$ (`ABL-104-SINGLE`) loses 65% of the LM gain (`76.92`) and all representation-rank gain (`61.69`).
2. **Empirical high-LR stability:** While both Standard Softmax (`86.35`, $n=1$) and Headwise-Gated Softmax (`79.22`, $n=3$) degrade severely at `2.4e-3`, KPA improves monotonically up to `3.0e-3` (**68.25 ± 1.10**, $-14.6\%$ vs. baseline, $t = -42.09, p = 0.0006$), though its best-vs-best margin over Headwise-Gated Softmax (`71.40 ± 0.33`) is not statistically significant at $\alpha = 0.05$ ($t = -3.84, p = 0.0616$).

---

### 5.2 123.6M Scale (GPT-2 Small): Widening Gains on Full WikiText-103 $\to$ GSM8K

Table 2 presents our 123.6M GPT-2 Small results on the full 118M-token WikiText-103 corpus followed by GSM8K continual learning.

| Model (123.6M GPT-2 Small, 41.0M tokens) | LR | $n$ | Params | WT103 Test PPL (↓) | Paired $t, p$ vs. KPA | EffRank (↑) | Forget $\Delta L$ (↓) | GSM8K PPL (↓) | tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IDEA-104-ISO` (KPA, Best)** | **`1.5e-3`** | **3** | **123.55M** | **39.02 ± 0.24** | **—** | 81.78 ± 4.38 | 1.866 ± 0.068 | **8.29 ± 0.01** | 10,082* |
| `IDEA-104-ISO` (KPA, Matched LR) | `1.0e-3` | 1 | 123.55M | 40.31 | — | **87.58** | 1.706 | 8.54 | 10,050* |
| `ABL-104-GATE` (Headwise Gate, Best) | `6.0e-4` | 3 | 123.66M | 41.75 ± 0.36 | $t=-8.03, p=0.0152$ | 85.78 ± 0.76 | **1.701 ± 0.123** | 8.73 ± 0.15 | 94,919 |
| `ABL-104-NODIST` ($\gamma_1=0$) | `1.5e-3` | 3 | 123.55M | 41.86 ± 0.34 | $t=-9.89, p=0.0101$ | 79.08 ± 1.85 | 1.864 ± 0.029 | 8.78 ± 0.05 | 14,929 |
| `ABL-104-ELMGATE` (Elementwise G1, Best) | `6.0e-4` | 3 | 130.63M | 41.99 ± 0.27 | $t=-12.27, p=0.0066$ | 86.07 ± 2.69 | **1.704 ± 0.057** | 8.64 ± 0.02 | 95,276 |
| `ABL-104-ELMGATE` (Elementwise G1) | `1.0e-3` | 3 | 130.63M | 42.41 ± 0.28 | $t=-41.17, p=0.0006$ | 82.91 ± 0.18 | 1.751 ± 0.064 | 8.61 ± 0.04 | 87,270 |
| `ABL-104-GATE` (Headwise Gate) | `1.0e-3` | 3 | 123.66M | 42.55 ± 0.25 | $t=-12.54, p=0.0063$ | 82.92 ± 1.06 | 1.819 ± 0.053 | 8.69 ± 0.09 | 93,422 |
| `ABL-104-SINGLE` ($M=1$) | `1.5e-3` | 3 | 123.55M | 45.13 ± 0.77 | $t=-11.98, p=0.0069$ | 73.61 ± 0.82 | 1.975 ± 0.084 | 8.55 ± 0.07 | 21,079 |
| **`BASELINE` (Standard, Best)** | **`1.0e-3`** | **3** | **123.55M** | **46.07 ± 0.41** | **$t=-19.56, p=0.0026$** | 75.80 ± 1.31 | 1.924 ± 0.046 | 9.00 ± 0.07 | 96,536 |
| `BASELINE` (Low LR) | `6.0e-4` | 3 | 123.55M | 47.63 ± 0.23 | $t=-31.48, p=0.0010$ | 80.47 ± 1.66 | 1.702 ± 0.096 | 9.11 ± 0.04 | 100,028 |
| `ABL-104-NOABST` (Row-Norm) | `1.5e-3` | 3 | 123.55M | 49.11 ± 1.35 | $t=-12.64, p=0.0062$ | 70.23 ± 1.28 | 2.130 ± 0.011 | 9.48 ± 0.27 | 12,559 |
| `BASELINE` (High LR) | `1.5e-3` | 3 | 123.55M | 53.08 ± 0.10 | $t=-143.54, p<0.0001$ | 68.57 ± 0.88 | 1.926 ± 0.096 | 9.92 ± 0.04 | 93,438 |

*\*Note: Eager KPA throughput is listed in Table 2; Flash-KPA Triton TF32 runs at `57.3k–59.5k tok/s` (`39.04` WT-103 PPL; Section 6). Additional boundary LR checks confirm `6.0e-4` as the peak for both `ABL-104-GATE` (`4.0e-4: 46.35`, `1.5e-3: 49.99`) and `ABL-104-ELMGATE` (`4.0e-4: 47.70`, `1.5e-3: 50.61`). On continual-learning forgetting, `ABL-104-ELMGATE` (`1.704 ± 0.057`) significantly outperforms KPA (`1.866 ± 0.068`, paired $t = +13.40, p = 0.0055$), and `BASELINE` (`1.924 ± 0.046`) shows no significant forgetting difference from KPA ($p = 0.4650$).*

![125M Training Dynamics and Scaling](figures/fig3_scaling_33m_125m.png)
![125M Controls, Causal Ablations, and 3-Seed Diagnostics](figures/fig4_125m_ablation_and_diag.png)

Key takeaways at 123.6M (token-matched 41.0M tokens, all main rows $n=3$):
1. **Verified against full LR-tuned `BASELINE`:** Testing `6.0e-4` (`47.63 ± 0.23`), `1.0e-3` (`46.07 ± 0.41`), and `1.5e-3` (`53.08 ± 0.10`) across 3 seeds each confirms `1.0e-3` as Standard Softmax's optimal 125M LR; KPA (`39.02 ± 0.24`) reduces test PPL by $-7.05$ ($-15.3\%, p = 0.0026$) and GSM8K PPL by $-0.71$ ($p = 0.0035$).
2. **Verified against elementwise G1 Gated Attention (`ABL-104-ELMGATE`, Qiu et al. NeurIPS 2025 strongest variant):** Even with $+7.08\text{M}$ ($+5.7\%$) more parameters (`130.63M`), `ABL-104-ELMGATE` peaks at `41.99 ± 0.27` WT-103 PPL and `8.64 ± 0.02` GSM8K PPL at `6.0e-4`—significantly behind KPA on WT-103 ($-2.97$ PPL, $t = -12.27, p = 0.0066$) and GSM8K ($-0.35$ PPL, $t = -22.26, p = 0.0020$). However, `ABL-104-ELMGATE` achieves significantly *lower* continual-learning forgetting (`1.704 ± 0.057` vs. KPA `1.866 ± 0.068`, $p = 0.0055$).
3. **All three 125M causal ablations confirmed at $n=3$:** Removing abstention (`ABL-104-NOABST`, `49.11 ± 1.35`, $p = 0.0062$) degrades below Softmax; collapsing to $M=1$ (`ABL-104-SINGLE`, `45.13 ± 0.77`, $p = 0.0069$) loses 87% of KPA's gain over baseline; and removing $L_2$ geometric dissociation (`ABL-104-NODIST`, `41.86 ± 0.34`, $p = 0.0101$) degrades KPA to the level of gated Softmax (`41.75–41.99`).

---

### 5.3 Diagnostic 3-Seed Confirmation: The Abstention–Lookup Trade-Off

To inspect fine-grained algorithmic behavior, Table 3 reports 3-seed confirmation ($d=256, L=6, T=128, \text{lr}=8\times 10^{-4}$) on three synthetic diagnostic tasks: finite-state tracking (`StateTrack`), clean and 15%-distractor-corrupted negation (`NegClean`, `NegNoisy15%`), and anagram order recovery (`OrderAnagram`).

| Model (Diagnostic, $n=3$) | StateTrack (↑) | NegClean (↑) | NegNoisy15% (↑) | OrderAnagram (↑) |
| :--- | :---: | :---: | :---: | :---: |
| **`IDEA-104-ISO` (KPA Full)** | **0.2845 ± 0.0168** | 0.5540 ± 0.1106 | 0.3975 ± 0.0660 | **0.3691 ± 0.0294** |
| **`ABL-104-NOABST` (KPA Row-Norm)** | 0.2689 ± 0.0032 | 0.9991 ± 0.0015 | **0.5877 ± 0.0171** | 0.3619 ± 0.0056 |
| `ABL-104-NODIST` ($\gamma_1=0$) | 0.2788 ± 0.0105 | 0.1759 ± 0.0164 | 0.1783 ± 0.0081 | 0.3585 ± 0.0159 |
| `ABL-104-SINGLE` ($M=1$) | 0.2773 ± 0.0100 | 0.1857 ± 0.0267 | 0.1760 ± 0.0036 | 0.3530 ± 0.0356 |
| `ABL-104-GATE` (Query Gate) | 0.2647 ± 0.0053 | 0.9997 ± 0.0006 | 0.5024 ± 0.0136 | 0.3295 ± 0.0097 |
| `BASELINE` (Softmax) | 0.2626 ± 0.0076 | **1.0000 ± 0.0000** | 0.5408 ± 0.0120 | 0.3589 ± 0.0064 |

This diagnostic breakdown reveals a clean mechanistic trade-off:
- **Full KPA (`IDEA-104-ISO`)** ranks #1 on `StateTrack` (`0.2845`) and `OrderAnagram` (`0.3691`), but converges slower in 600 low-LR steps on the 6-candidate / 5-negation `NegClean` lookup task (`0.5540`) and significantly underperforms Softmax on `NegNoisy15%` (`0.3975 ± 0.0660` vs. `0.5408 ± 0.0120`, $t = -4.51, p = 0.0459$), likely because strong initial $E_{\text{free}}$ abstention damps early gradients on sparse exact-copy rules.
- **Row-Normalized KPA (`ABL-104-NOABST`)** eliminates this short-horizon convergence lag (`NegClean = 0.9991`) and reaches the highest mean `NegNoisy15%` accuracy (`0.5877 ± 0.0171`), significantly outperforming Headwise Gate (`0.5024 ± 0.0136`, $+8.5\text{pt}$, paired $t = +9.85, p = 0.0102$) and showing a non-significant positive trend over Softmax (`+4.7pt`, paired $t = +3.31, p = 0.0802$, not significant at $\alpha = 0.05$). This suggests that multi-stage $L_2$ proofreading helps suppress distractors without abstention, while natural language modeling benefits from *both* $L_2$ proofreading and $E_{\text{free}}$ abstention.

---

## 6. Flash-KPA Triton Kernel, Equal Wall-Clock Pareto, and Long-Context Extrapolation

### 6.1 Flash-KPA: $O(T)$-Memory SRAM-Tiled Triton Kernel

Unlike Softmax FlashAttention (which requires online `max`/`exp` rescaling across key blocks), KPA's Michaelis–Menten denominator $D_i = 1 + \sum_{j \le i} k_{0,ij} L_{ij}$ is **purely additive**. Each query tile accumulates the numerator $\sum_j k_{0,ij} S_{ij}^{(3)} v_j$ and denominator $\sum_j k_{0,ij} L_{ij}$ in fp32 registers in a single causal pass over key tiles, then multiplies by $E_{\text{free}, i} = 1 / D_i$ once at the end (`lab/flash_kpa.py`). We pair this with a closed-form two-pass tiled backward ($dQ$ pass + $dKV/d\gamma$ pass, zero atomic contention).

Verified on an **NVIDIA RTX 5090** (PyTorch 2.11+cu128, Triton 3.6.0; VRAM reported in decimal MB/GB from `bytes / 1e6`):
- **Numerical Parity by Precision Mode:** In IEEE fp32 mode, Flash-KPA matches eager fp32 to `1.34e-7` forward and `5.96e-8`–`8.94e-7` across all 7 backward gradients (`dq0, dk0, dqm, dkm, dv, dg0, dg1`). In faster reduced-precision Tensor Core modes, forward max abs error vs. eager fp32 is `8.62e-4` (TF32) and `1.20e-3` (BF16).
- **Layer Latency & $O(T)$ Memory Scaling:**

| Setting ($H=12, d_h=64$) | Eager KPA (ckpt) | Flash-KPA Triton (FP32) | **Flash-KPA Triton (TF32)** | cuDNN SDPA | Speedup / VRAM Savings (TF32 vs. Eager) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B=8, T=256` | `4.33 ms` / `783 MB` | `3.23 ms` / `88.6 MB` | **`0.79 ms` / `88.6 MB`** | `0.063 ms` / `71.8 MB` | **`5.5×` / `8.8×`** |
| `B=8, T=512` (125M) | `31.45 ms` / `3,008 MB` | `10.62 ms` / `157.7 MB` | **`2.30 ms` / `157.7 MB`** | `0.128 ms` / `126.2 MB` | **`13.7×` / `19.1×`** |
| `B=4, T=1024` | `63.33 ms` / `5,931 MB` | `19.71 ms` / `161.9 MB` | **`4.07 ms` / `161.9 MB`** | `0.214 ms` / `129.4 MB` | **`15.6×` / `36.6×`** |
| `B=2, T=2048` | `127.82 ms` / `11,782 MB` | `37.87 ms` / `174.5 MB` | **`7.50 ms` / `174.5 MB`** | `0.374 ms` / `142.0 MB` | **`17.1×` / `67.5×`** |
| **`B=1, T=4096`** | `258.19 ms` / **`23,509 MB`** | `74.91 ms` / `224.8 MB` | **`14.27 ms` / `224.8 MB`** | `0.688 ms` / `192.3 MB` | **`18.1×` / `104.6×`** |

- **125M End-to-End Training Throughput:** Full 123.55M model throughput jumps from `10,282 tok/s` (eager, `7.89 GB`) to **`59,498 tok/s`** (`Flash-KPA TF32`, `7.22 GB`) — a **`5.79×` end-to-end speedup**, narrowing the wall-clock gap to cuDNN FlashAttention SDPA (`102,432 tok/s`, `6.88 GB`) from **`9.96×` down to `1.72×`**.

### 6.2 Equal Wall-Clock Shootout & Zero-Shot Long-Context Extrapolation (125M)

To rigorously separate **data-efficiency** from **wall-clock compute-efficiency**, we train all three 125M models on the exact same RTX 5090 for an equal wall-clock budget ($\approx 715\,\text{s}$): `IDEA-104-ISO` (Flash-KPA TF32, 2,500 steps = 41.0M tokens), `BASELINE` (4,400 steps = 72.1M tokens, $1.76\times$ more data), and `ABL-104-GATE` (4,200 steps = 68.8M tokens, $1.68\times$ more data), then evaluate zero-shot extrapolation up to $T=4096$ (`8×` training context).

| 125M Equal Wall-Clock (~715s on RTX 5090, $n=1$) | Steps / Tokens | Train Sec / tok/s | WT103 `T=512` (↓) | `T=1024` (2×) | `T=2048` (4×) | `T=4096` (8×) | Forget $\Delta L$ (↓) | GSM8K PPL (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `IDEA-104-ISO` (Flash-KPA TF32) | 2,500 / 41.0M | 714.6s / 57.3k | 39.04 *(matches eager 38.83)* | 46.21 *(1.18×)* | 104.88 | 182.27 | 1.863 | 8.335 |
| `BASELINE` (SDPA, 1.76× tokens) | 4,400 / 72.1M | 714.8s / 100.8k | 34.94 | **41.43** *(1.19×)* | **73.29** | 128.45 | 1.522 | 8.390 |
| `ABL-104-GATE` (Headwise, 1.68× tok) | 4,200 / 68.8M | 701.2s / 98.1k | **33.24** | 45.43 *(1.37×)* | 75.76 | **121.99** | **1.369** | **8.126** |

![Flash-KPA Triton Scaling and Equal Wall-Clock / Long-Context Extrapolation](figures/fig5_flash_kpa_pareto.png)

Three transparent conclusions emerge from this single-seed ($n=1$) approximately equal wall-clock benchmark (pretraining times: `714.6s` KPA, `714.8s` `BASELINE`, `701.2s` `ABL-104-GATE`):
1. **Flash-KPA achieves a 5.63× pretraining wall-clock speedup over eager KPA:** Flash-KPA TF32 completes 2,500 pretraining steps in **11.9 minutes (`714.58s`)** vs. **67.0 minutes (`4,021.22s`)** for eager KPA pretraining, reaching `39.04` WT-103 test PPL (compared to eager 3-seed mean `39.02 ± 0.24`, `s=42`: `38.83`; note `run_flash_kpa_wallclock_and_longctx.py` uses an independent data-sampling RNG state rather than bit-identical eager batch order) while holding eval VRAM flat at `4.75 GB` (decimal) across `T=512..4096`. Subsequent 300-step GSM8K continual learning (not included in the 11.9-minute pretraining time) reaches `8.335` PPL.
2. **KPA loses under equal wall-clock time (compute-bound regime):** Because Flash-KPA TF32 remains $1.72\times$ slower per step than cuDNN FlashAttention SDPA, both `BASELINE` (`34.94` WT-103, `1.522` forgetting) and headwise `ABL-104-GATE` (`33.24` WT-103, `1.369` forgetting, `8.126` GSM8K) clearly outperform KPA on equal wall-clock time. On GSM8K, KPA (`8.335`) trails `ABL-104-GATE` (`8.126`) and differs from `BASELINE` (`8.390`) by `0.055` PPL on a single seed ($n=1$, no variance estimate). Moreover, KPA exhibits the **highest continual-learning forgetting** (`1.863` vs. `1.522` / `1.369`) in this setting.
3. **Long-context extrapolation:** At $2\times$ context (`T=1024`), KPA's relative degradation (`1.18×`) is essentially tied with `BASELINE` (`1.19×`) and better only than headwise `ABL-104-GATE` (`1.37×`). At $4\times\text{--}8\times$ context (`T=2048, 4096`), KPA degrades noticeably worse (`104.9 / 182.3`, `4.67×`) than both `BASELINE` (`73.3 / 128.5`, `3.68×`) and `ABL-104-GATE` (`75.8 / 122.0`, `3.67×`), likely because its unscaled additive denominator $1 + \sum_{j \le i} k_{0,ij} L_{ij}$ grows linearly with $T$.

### 6.3 Scope Limits & Summary of Trade-Offs

Our claims are strictly limited to **matched-projection, iso-token (data-matched) language modeling in a short-budget regime** at 33.5M and 123.6M parameters (`T=256, 512`), not equal wall-clock compute, continual-learning forgetting minimization, or long-context extrapolation. Specifically: (i) under approximately equal wall-clock time (`701–715s`, $n=1$), KPA loses to cuDNN FlashAttention baselines on WT-103 PPL (`39.04` vs. `34.94` / `33.24`), forgetting (`1.863` vs. `1.522` / `1.369`), and 4×–8× context (`104.9/182.3` vs. `73.3/128.5` / `75.8/122.0`); (ii) even at matched 41.0M tokens, elementwise G1 Gated Attention (`ABL-104-ELMGATE`, `1.704 ± 0.057`) achieves significantly lower forgetting than KPA (`1.866 ± 0.068`, $p = 0.0055$); (iii) on 3-seed short synthetic noisy negation (`NegNoisy15%`), full KPA significantly underperforms Softmax (`0.3975 ± 0.0660` vs. `0.5408 ± 0.0120`, $t = -4.51, p = 0.0459$); (iv) all pretraining uses a short token budget ($\approx 0.33$ tokens per parameter at 123.6M), so the advantage may shrink with longer training; (v) causal ablations were trained only at KPA's learning rate and not re-tuned; (vi) at 33.5M, KPA's best-vs-best margin over the headwise gate is not significant ($p = 0.0616$), and all reported $p$-values are uncorrected for multiple comparisons; and (vii) scaling to $\ge 1\text{B}$ parameters, length-normalized denominators for long contexts, and generative few-shot exact-match reasoning benchmarks remain unverified.

---

## 7. Conclusion

We presented **Kinetic Proofreading Attention (KPA)**, a matched-projection attention mechanism without exponential Softmax weighting grounded in Hopfield–Ninio multi-stage proofreading and Michaelis–Menten saturation. Under **matched projection and token budgets** in a short-budget regime ($n=3$ seeds), KPA significantly lowers WT-103 test perplexity relative to LR-tuned Standard Softmax at both 33.5M ($-14.6\%, p = 0.0006$) and 123.6M ($-15.3\%, p = 0.0026$). At 123.6M, KPA also significantly lowers WT-103 test perplexity relative to headwise Query-Gated Softmax ($-6.5\%, p = 0.0152$), elementwise G1 Gated Attention with $+7.08\text{M}$ more parameters ($-7.1\%, p = 0.0066$), and all three 3-seed causal ablations ($p \le 0.0101$), and achieves lower GSM8K continual-transfer perplexity than Softmax ($p = 0.0035$) and elementwise G1 gate ($p = 0.0020$), while at 33.5M its margin over the headwise gate is not significant ($p = 0.0616$). Our Flash-KPA Triton kernel cuts single-layer latency up to $18.1\times$ and 4k VRAM by $104.6\times$ (achieving $5.79\times$ higher 125M training throughput). Equally important, KPA currently **loses** to cuDNN FlashAttention baselines under equal wall-clock time, shows higher continual-learning forgetting than gated Softmax, degrades faster at 4×–8× zero-shot context extrapolation, and underperforms on short synthetic noisy-negation lookup—defining concrete hardware and algorithmic targets (sub-`1.25×` kernel overhead and length-normalized denominators) for future work.

---

## References

- Hopfield, J. J. (1974). Kinetic Proofreading: A New Mechanism for Reducing Errors in Biosynthetic Processes Requiring High Specificity. *Proceedings of the National Academy of Sciences (PNAS)*, 71(10), 4135–4139.
- Ninio, J. (1975). Kinetic amplification of enzyme discrimination. *Biochimie*, 57(5), 587–595.
- Qiu, Z., Wang, Z., Zheng, B., Huang, Z., Wen, K., Yang, S., Men, R., Yu, L., Huang, F., Huang, S., Liu, D., Zhou, J., & Lin, J. (2025). Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free. *Advances in Neural Information Processing Systems (NeurIPS 2025)*.
- Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing*, 568, 127063.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS 2017)*.
- Wang, R. Z. (2026). Abstention and Noise Filtering: Two Missing Primitives of Softmax Attention. *arXiv preprint arXiv:2609.22005*.
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. *ICLR 2024*.
- Zuhri, Z. M. K., Fuadi, E. H., & Aji, A. F. (2026). Softpick: No Attention Sink, No Massive Activations with Rectified Softmax. *Findings of the Association for Computational Linguistics: ACL 2026*, pp. 18179–18213.
