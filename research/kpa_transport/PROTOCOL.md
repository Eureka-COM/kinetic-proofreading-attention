# Source checkpoints in one SDPA call

Pilot on WT103 at 125M. Use five RTX 5090 devices, one per seed, and rotate five methods through the five serial positions. Use the same training starts, common parameters, guarded spans, optimizer, LR 0.001 and 640 cosine updates of 32 × 512 tokens. Discard four warm-up updates on separate models. Time training including sampling and optimizer, excluding setup and evaluation. Record the BF16 SDPA autograd node and check output, Q/K/V and gate relative L2 against FP32 (each below 2% on random inputs). No test split.

Use the prior combined kernel for KPA and identical fused full RoPE preparation for all SDPA methods. Standard gate and both new methods share a gate projection. The two new methods spend the last two value channels on source rates. Fixed changes only the denominator to the value for source probabilities 0.5. It keeps the query gate, position term and learned numerator.

Advance if mean paired throughput is at least 95% of standard SDPA, mean held-out NLL no more than 0.01 nat above the ordinary gate, and the learned denominator beats fixed by at least 0.005 nat on average with wins on at least four seeds. Report each condition separately. This is a short screening decision, not a test of long-run equivalence or a replacement for the original KPA checkpoints.

## Follow-up after the synthetic length sweep and independent design review

This separate exploratory screen is motivated by the core timing crossover between 512 and 2048, before measuring language-model performance at 8192. Train directly at length 8192 with two sequences per update, 384 updates, same peak LR, guarded spans and five seeds. Rotate standard SDPA, ordinary gate, linear kinetic attention, a linear gate normalized only by source mass M, and a hybrid with ordinary gates in layers 4, 8 and 12 and the linear kinetic rule elsewhere. Compare NLL and throughput against the ordinary gate. Evaluate on the same held-out tokens with context reset every 512 and every 8192. Report the signed change and quarter losses, which do not establish retrieval quality.

Last on each machine, run the mass-only SDPA control at 512 with the original 640 updates and seed. Compare quality with the original 512 study, verifying training starts and common weights. This control was added after the pilot began. Do not infer timing differences across machine sets. For both mass-only controls use g E[mV]/(E[m]+1e-8). Check whether the extra burden terms lower mean paired NLL by 0.005 nat. Do not change the earlier criteria.
