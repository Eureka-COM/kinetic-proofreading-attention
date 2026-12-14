# Does the speed advantage survive a matched time budget?

Six new seeds (1301, 3511, 5557, 7523, 9601, 11551). Use a different RTX 5090 per seed and run all six methods serially on that device in a balanced order. Shared weights, the retained gate projections, data starts, LR 0.001 and AdamW settings match across methods. Use full RoPE for every layer, head width 64. Each four-layer pattern repeats three times.

| Name | Layers 1–4 |
|---|---|
| base | global SDPA × 4 |
| gate | global gated SDPA × 4 |
| hybrid | linear × 3, global gated SDPA |
| local | adjacent SDPA × 2, linear, global gated SDPA |
| gated | adjacent gated SDPA × 2, linear, global gated SDPA |
| kinetic | adjacent KPA × 2, linear, global gated SDPA |

Adjacent means the current causal prefix of a 64-token block and its entire predecessor. All variants read exactly the same positions within local layers. The SDPA implementation makes overlapping pairs and discards unused outputs. Its measured speed includes that cost. The local KPA variant learns six rates per head and does not use an extra query gate. Rebuild AdamW after replacing modules.

## Budgets and decision

Train a 125M-class language model on WikiText-103 with two sequences of 8192 per update. Use the same 16 guarded spans as kpa_transport, with no official test data. Warm up the device on a disposable model for five steps per method. Warm up the learning rate over 48 steps and keep it steady. After step 560, clone model, optimizer and sampler. On this branch cool to 10% with cosine decay in 80 updates. Evaluate at exactly 10,485,760 tokens. Resume the untouched main run for a total of 180 seconds including sampling and optimizer, excluding warm-up trial, snapshot, branch work and evaluation. Cool the main run over its final 12.5% by elapsed time. Stop at the first complete update crossing the budget.

Primary paired contrasts are hybrid minus gate and kinetic minus gated at 180 seconds. Lower mean NLL is better. An engineering lead requires mean delta at most −0.01 nat/token and at least five of six wins. Reverse the sign and wins for a deficit. Otherwise call the result unresolved. Also report the matched-token sign and speed. Compare with base and the ungated local control as diagnostics. Do not infer significance or LR optimality.

## Counterfactuals at the timed endpoint

Compare full 8192 with resets every 512 on the same held-out targets. Within each pair of adjacent 8192 windows swap the first 7168 inputs, leaving positions and the last 1024 inputs intact. Score the same last 512 targets per window. Positive swapped minus intact NLL indicates sensitivity to the true distant prefix. For frozen kinetic layers also replace the value ranking with same-mask SDPA times the KPA row sum. Compare the intervened model with its unmodified score. This is a dependence test, not a retrained control.

### Clarification during training, before any endpoint record was received

The primary score for both budgets is the arithmetic mean of 16 guarded span NLLs, as in the preceding kpa_transport series. Each span has 32,768 predictions so token weighting gives the same answer. Compute paired deltas before rounding or taking the exponential. The official validation split is secondary. Reject incomplete six-arm records. Report failure to meet the budget explicitly if it occurs. Retry infrastructure failures only with the same seed and full order.

Independent code review identified a boundary overlap in the adjacent-window prefix swap. In one direction the first replacement input coincides with the last target index. Exclude the original swap from all conclusions and the main summary. This diagnostic runs after all training, on inputs created by concatenation, without changing parameters or stored data. Keep the raw values for audit only. The ordinary hold, validation and reset evaluations do not swap any inputs. Use disjoint spans in a separate replication for this question.

### Disjoint donor experiment

Before reading primary endpoint scores, specify a separate five-seed replication on the first five seeds above. Train gate, hybrid, kinetic, gated and mass-only for 640 updates each, with the identical 48/560/80 schedule and sampler. Use the new direct local Softmax kernel for gated and mass-only. In mass-only layers compute the KPA row sum with V=1, multiply by the output of local SDPA and train through both paths. Kinetic and mass-only have identical trainable parameter shapes. This is an attribution control. Compare their paired NLLs and measure the loss of both directions of a frozen swap. The new control has higher compute cost per token.

For the distant test, use the corresponding window of span (j+8) mod 16 as donor. All paired spans are disjoint and separated by about half the training stream. Score the same last 512 targets as before with 1024 intact inputs. Compare on the same windows, at the same positions. The donor has no overlapping corpus indices. Repeated phrases and changed topic continuity remain possible. This probe indicates whether the actual history helps prediction on average. It is not a lookup task.

### Exploratory longer replication after seeing partial main results

Use three more seeds (1987, 4271, 8179). Compare kinetic, gated with the direct kernel, and calibrated gated with that same kernel. Rotate each method through each order position once. At initialization match only the six local layers' 72 per-head mean row sums to kinetic on two 8192-token training sequences. Compute the targets from the actual kinetic hidden states and the bias fits from successively calibrated gated hidden states. Use BF16 autocast with a fresh context for each block. Gate variance, input-dependence, gradients, and the value ranking need not agree.

Measure 640 updates using the same branch as before and 2500 updates (40,960,000 tokens) using 48 updates of warm-up, 2140 steady updates and 312 cooling updates. Report actual training throughput excluding branch work, validation, compilation warm-up and calibration. Compare paired held NLL and speed against both gated variants. Label kinetic promising at this horizon only if it beats both variants by at least 0.01 nat on average and wins on each seed against both. Otherwise report the differences without an engineering lead. This is an exploratory extension at fixed LR, with no wall-clock ranking from interpolated losses.
