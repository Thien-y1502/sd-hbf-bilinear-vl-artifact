# SD-HBF Locked Experimental Package

**Freeze date:** 2026-09-15

This archive is the experimental record to be used as the basis for manuscript writing.
The architecture and main experimental protocol are now frozen.

## 1. Locked main model

Final main classifier:

- Frozen CLIP/OpenCLIP image and text embeddings.
- Projection to a common feature space.
- Hirota-inspired raw operator:
  `B_alpha(v,t) = h(v,t) + alpha * b(v,t) + b0`
- **Fixed alpha = 0.25**, selected on CLASH validation performance in Phase 1.5.
- Shared operator is evaluated in both modality orders:
  `B(v,t)` and `B(t,v)`.
- Swap decomposition:
  `h_plus = (B(v,t)+B(t,v))/2`
  `h_minus = (B(v,t)-B(t,v))/2`
- Classifier input:
  `z = [h_plus ; |h_minus|]`
- **No pairwise ranking loss in the final main model.**

Do not replace the final model with the Phase-2B ranked model.

## 2. Locked scientific interpretation

Allowed central mathematical statement:

- `h_plus` is swap-invariant.
- `h_minus` is swap-sensitive / sign-changing under a modality swap.
- For the raw bilinear form, the decomposition corresponds to symmetric and skew-symmetric components.

Do **not** claim from mathematics alone that:
- `h_plus` equals semantic agreement; or
- `h_minus` equals contradiction.

The contradiction interpretation is empirical and must be presented as a tested hypothesis.

## 3. Main CLASH result

Five-seed fair benchmark:

- MUTAN: AUROC **0.817747 ± 0.004093**
- BLOCK: AUROC **0.812936 ± 0.003064**
- SD-HBF: AUROC **0.810935 ± 0.003240**
- MFB: AUROC **0.808772 ± 0.003953**
- MCB: AUROC **0.807135 ± 0.002662**

SD-HBF does **not** beat MUTAN in raw AUROC.

SD-HBF uses **339,137 parameters**, versus MUTAN's **591,041**, a reduction of
**42.62%**.

Therefore the supported framing is:
**competitive in-domain performance with a substantially more compact structured fusion head**,
not state-of-the-art classification accuracy.

## 4. Alpha ablation

Phase 1.5 selects fixed `alpha = 0.25` by mean validation AUROC.

Key validation results:
- H + 0.25B: **0.793781**
- learned alpha: **0.792858**
- H + 0.50B: **0.791626**
- H-only: **0.789119**
- H + B: **0.784886**
- B-only: **0.777187**

Interpretation supported by the experiment:
the low-rank branch can help when its contribution is reduced, whereas full-strength
`alpha = 1` is suboptimal under this protocol.

Do not claim that the learned-alpha variant learned an optimal weighting; it remained near its initialization.

## 5. Mechanism evidence

Diagnostic supervision was used only to test the representation, not as the final classifier.

For `|h_minus|`:
- linear-probe AUROC: **0.693227**
- 95% bootstrap CI: **[0.673530, 0.713527]**
- paired one-sided Wilcoxon p: **1.4138e-05**
- object -> attribute AUROC: **0.659928**
- attribute -> object AUROC: **0.686000**
- raw norm AUROC: **0.524173**

Supported statement:
`|h_minus|` contains measurable contradiction-related information.

Do not claim the norm alone is a strong contradiction detector.

## 6. Swap/ranking ablation

Three-seed Phase 1.5:
- SD no ranking: AUROC **0.786706**
- bidirectional concat no ranking: **0.785596**
- bidirectional concat + ranking: **0.786652**
- SD + ranking: **0.784826**

Ranking improves representation diagnostics but does **not** improve the final SD classifier.
It is therefore a diagnostic/control experiment, not part of the final main model.

The SD-vs-bidirectional performance gain without ranking is small and should not be described
as a large or statistically established classification improvement.

## 7. External SugarCrepe result

Zero-shot transfer after CLASH training; no SugarCrepe tuning:

- CLIP cosine: pair accuracy **0.812142**
- MUTAN: **0.686380 ± 0.006406**
- BLOCK: **0.686273 ± 0.005581**
- SD-HBF: **0.665264 ± 0.005507**
- MFB: **0.647584 ± 0.002597**
- MCB: **0.645560 ± 0.005243**
- CLASH-trained text-only control: **0.549594**

SD-HBF does **not** demonstrate strong external compositional generalization and does not beat MUTAN/BLOCK.

Allowed statement:
external transfer remains limited, although SD-HBF exceeds MFB/MCB in this protocol.

Do not claim external SOTA or stronger SugarCrepe robustness than CLIP/MUTAN/BLOCK.

## 8. Phase 2B negative/control result

Adding the same CLASH pairwise ranking objective to MUTAN, BLOCK and SD-HBF did not rescue SugarCrepe transfer:

- MUTAN: 0.686380 -> 0.673306
- BLOCK: 0.686273 -> 0.668433
- SD-HBF: 0.665264 -> 0.654054

For SD-HBF, ranking improved SugarCrepe accuracy in only 1/5 seeds;
one-sided sign-test p = **0.96875**.

This supports stopping architecture/objective tuning and reporting the limitation transparently.

## 9. Efficiency evidence

Head-only profiling because the frozen CLIP encoder is shared:

- SD-HBF trainable params: **339,137**
- MUTAN trainable params: **591,041**
- parameter reduction: **42.62%**
- approximate profiler FLOPs: SD-HBF ~**0.870M**, MUTAN ~**1.188M**
- approximate FLOP reduction: ~**26.77%**
- batch-256 median latency: SD-HBF **11.03 ms**, MUTAN **7.39 ms**

Supported efficiency language:
**parameter-efficient / compact / lower-FLOP fusion head**.

Do not claim latency superiority.
GPU-memory profiling did not produce reliable values and should not be used as a positive claim.

## 10. Final paper framing

Recommended central framing:

> A compact, mathematically structured bilinear fusion framework that decomposes
> swap-invariant and swap-sensitive cross-modal interactions and provides empirical
> evidence that the swap-sensitive component captures contradiction-related information,
> while retaining competitive in-domain classification performance with substantially fewer parameters.

The paper should **not** be framed as:
- SOTA contradiction classification;
- superior external generalization;
- fastest fusion method;
- proof that h_minus is contradiction by construction.

## 11. Experimental freeze rule

From this point:
- do not tune alpha;
- do not add modules;
- do not tune ranking loss;
- do not tune on SugarCrepe;
- do not silently replace the five-seed results;
- any later experiment must be labeled post-lock / additional validation.

Use the CSV files in `tables/` and executed notebooks in `notebooks/` as the manuscript evidence base.
