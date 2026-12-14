# Does a single initial gate bias suffice at 8,192?

Exploratory protocol after the two reviews of 92a1a89. Freeze the following choices before training. The earlier 13.2% speed advantage compared two architectures. The effect of retaining KPA in the six local layers has to be measured against the direct local kernel, with the other six layers unchanged.

## Design

Repeat seeds 1987, 4271 and 8179 from the previous 40.96M extension, then add seeds 3059, 6217, 10513. One RTX 5090 per seed. Each runs all six arms serially. Let the arms in index order be kinetic, calibrated, zero, shared, zero_low, shared_low. Add the seed index modulo six to the sequence 0,1,5,2,4,3. Every arm occupies each position once and each ordered pair of successive arms occurs once. In particular, calibrated moves away from first position for seed 8179. Repeats check sensitivity to rerunning. A different device and nondeterminism preclude attributing changes solely to order.

Use the same 125M-class 6 local / 3 FLA / 3 global gated layout, full-width RoPE, adjacent 64-token blocks, 16,384 tokens per update, AdamW and gradients as in kpa_triad. The local layers use either three-stage KPA or direct local gated Softmax. Zero and shared initialize 72 independent trainable local gate biases to 0 or −1.52. No calibration data or KPA pass is used to initialize those arms. Calibrated matches each of 72 initial gains to KPA using two training sequences, as before. All peak LRs are 0.001 except the two low arms at 0.0006. No method-specific LR search.

The main run has 2,500 updates including 48 warm-up and 312 final cooling updates. At step 560 copy model, AdamW and sampler and train the copy for 80 cooling updates. Use each arm's own peak LR throughout, ending at 10%. Compare endpoint NLL at 40,960,000 tokens. The 10,485,760-token branch is secondary. Time the main run without warm-up on a disposable model, branch, evaluation, initial construction, hashing or calibration. Measure one-time calibration separately after warm-up. No inference on equal-time quality.

The 16 original guarded WikiText-103 spans form the common evaluation (equal-weight mean NLL across spans, then paired within seed). On the three added seeds also exclude 16 additional spans centred at (4j+1)/64 of the stream with 4,096-token guards on both sides. Evaluate these only at the long endpoint. These spans are new for this experiment but previous models may have trained on the text. Report the two seed groups separately. No official test split.

## Decisions

- Primary difference is shared minus calibrated. Advance shared to a longer timing comparison if the absolute paired mean is at most 0.01 nat/token and the mean on additional spans is at most +0.01. Also report the paired SD, seed-level differences and leave-one-out range. This is a practical screening rule, not an equivalence test.
- Compare shared minus zero within each LR and the difference of those two contrasts. Compare zero_low with calibrated. If zero_low comes within +0.01 nat of calibrated, LR alone is a plausible competing explanation at these settings. A worse result only rules out this specific alternative.
- Contrast kinetic with shared and calibrated. Require at least 0.01 nat improvement and five of six wins against both to call an engineering lead for kinetic at this budget. Defer layer placement and large equal-time claims. Report all trials, including unsuccessful comparisons. Require complete six-arm records. Retry infrastructure failures with identical settings.

## Adaptive follow-up at LR 0.0006

After all six zero_low versus kinetic and calibrated comparisons were visible, add a secondary check to avoid varying the LR on only one side. At fixed 0.0006 run kinetic and calibrated, plus a fresh zero_low on the same GPU as these two. Keep all six seed and split assignments, and both budgets unchanged. Use all six permutations of the three arms. This is a within-device comparison at the low LR. Report the repeated zero_low differences and the changes from LR 0.001 on the same seeds for kinetic and calibrated. The latter cross-run comparisons can contain device and order effects. Keep the original decisions unchanged. Assess any low-rate lead separately with the same mean NLL margin of 0.01 and five wins out of six. No claim of optimal LR, statistical equivalence, validation on independent seeds or equal-time quality.
