# Evaluation contracts and conventions

## LTCS components

The numerical definitions and epsilon conventions are preserved from the experiment's
independent evaluation branch. With epsilon = 1e-6:

| Component | Calculation |
| --- | --- |
| S_sup | Sum(leaf_probability * lesion_probability) / (Sum(lesion_probability) + epsilon); zero below minimum lesion evidence. |
| S_sym | 1 - class-specific empirical CDF of leave-one-out real-reference distances, evaluated at the generated descriptor's shrinkage Mahalanobis distance. |
| S_det | min(1, (median RR biased RBF-MMD + epsilon) / (median GR biased RBF-MMD + epsilon)). |
| S_nov | exp(-abs(log(max(r, epsilon)))) * (1 - duplicate_ratio), where r is median generated-to-training distance / (median reference-to-training distance + epsilon). |

Novelty distances are class-matched minimum cosine distances to the current training
episode, clipped to [0,2]. The duplicate threshold is the real-reference distance
distribution's 5th percentile using linear interpolation and a strict `<` comparison.
Whole-image features must be L2-normalized. Detail features must use the same frozen
extractor and preprocessing for every role. GR means generated/reference; RR means
reference/reference. Each RR draw uses two disjoint subsets without replacement.
RBF bandwidth is the median pairwise distance in the independent class reference set.
Class LTCS is `4 / sum(1 / maximum(components, 1e-6))`. Thus a zero component
produces a very small positive score under the preserved numerical convention.
Macro LTCS is the unweighted mean of class LTCS values, not the harmonic mean
of the four macro components. CSA and Leak are separate diagnostics, not LTCS components.
Lesion evidence outside the leaf is retained rather than clipped away.

## Array API

`parcgan.ltcs.calibrate_reference` and `evaluate_ltcs_set` operate on dictionaries:

- `attributes`: float [N,9], with lesion area / leaf area, component count per
  10,000 leaf pixels, area-weighted irregularity, CIELAB means [L,a,b] and
  CIELAB standard deviations [L,a,b]. All reference attributes must be finite.
- `details`: finite float [N,D_detail], independently measured local detail features.
- `whole`: finite L2-normalized float [N,D_whole].
- `valid_masks`: bool [N], indicating measurable leaf/lesion evidence.
- Generated sets also require `validity`: float [N] from `support_validity`, and
  `diagnostics`: a list of N dictionaries. Rows contain `class_name` and `image_id`.
- Reference metadata uses `source_rows` and `class_calibration`; schedules returned
  by calibration are reused for every compared method. The demo shows a complete call.

Missing-lesion generated outputs remain in the set: their symptom score is zero,
their local features use the zero sentinel and they still contribute to set metrics.
Each class needs at least max(3,2*m) reference samples and m generated samples.
Insufficient sample counts and degenerate bandwidths raise errors; no replacement
or relaxed thresholds are silently introduced.

Keep evaluator-development (`eval-dev`), metric-reference (`metric-ref`) and
episode-training (`pool`) roles disjoint by both image hash and leaf-group identity.
`validate_independent_roles` provides this check when external manifests are supplied.
No real role manifests, evaluator architecture, weights, or extractor are bundled.

## Statistics

`crossed_paired_bootstrap(labels, predictions_a, predictions_b, test_groups, ...)`
accepts labels/groups [T] and paired class predictions [E,S,T] for episodes,
paired classifier seeds and fixed test images. Every draw resamples episodes and
test leaf groups independently with replacement, shares the group draw across all
methods/episodes/seeds, and keeps all views within a sampled group together.
Seeds stay paired and are averaged within each replicate; they are not independent
bootstrap units. Class membership for macro F1 is fixed by `num_classes` even when
a draw lacks a class. CIs use the 2.5th/97.5th percentiles with linear interpolation.

The preserved `p_two_sided` is a smoothed bootstrap sign-tail estimate:
min(1, 2*min((count(delta<=0)+1)/(B+1), (count(delta>=0)+1)/(B+1))).
It is not a null-centered permutation-test p-value; its inferential interpretation
requires care. The demo's 200 draws are for speed; the analysis default is 2000.
Use the manuscript's prespecified replicate count and comparison family for analysis.
`holm_adjust` performs the Holm step-down correction and returns results in input order.
Provide the complete prespecified family, including nonsignificant comparisons.

```bash
python evaluate_statistics.py ./data/predictions.npz --num-classes 5 --replicates 2000
```

NPZ fields: `labels`, `test_groups`, `predictions_a`, `predictions_b`.
Use integer/string group IDs without object arrays (`allow_pickle=False`).
Optional `--family-pvalues` accepts the complete family and adjusts it independently
of the single contrast loaded from the NPZ.

`paired_quality_correlations` retains budget observations inside checkpoint blocks,
resamples episodes and checkpoint blocks, and compares Spearman correlations with
utility for LTCS, negative FID and negative KID. Required record fields are
`generation_set_id`, `episode_id`, `method`, `checkpoint_id`, `delta_macro_f1`,
`ltcs`, `fid`, `kid`. Degenerate correlation draws raise an error.

## Other metrics

FID defaults to population covariance (division by N), preserving the experiment's
convention; `covariance_divisor="N-1"` explicitly selects sample covariance.
KID is the unbiased degree-3 polynomial MMD estimate and may be negative.
Both functions accept supplied features; a generic feature demonstration is not
equivalent to a published Inception FID/KID protocol. Classification metrics report
accuracy, macro precision/recall/F1 and a fixed-class confusion matrix.
