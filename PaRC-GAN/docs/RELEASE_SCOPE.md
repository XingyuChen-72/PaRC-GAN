# Release scope and provenance

This review release was constructed using a source allowlist, not a filtered copy
of the experiment tree. No Git history or experiment configuration was copied.

Retained numerical sources:

- Independent metric kernels and symptom-reference scoring from `parcgan/metrics.py`.
- Reference calibration and class/macro aggregation from `parcgan/ltcs_pipeline.py`.
- Only reference fitting, distance and leave-one-out methods from the shared
  morphology statistics class, renamed `MetricSymptomDistribution`; its generation
  sampling method and physical sampling bounds were removed.
- Optional descriptor measurement and probability-map postprocessing functions.
- Statistical functions from `parcgan/statistics.py` and feature-only FID/KID kernels.

New release-only code provides a synthetic demo, input guards, prediction-only
classification metrics, a statistics CLI, regression tests and a disclosure audit.
Evaluation equations, epsilon conventions and resampling semantics are preserved.

Excluded: all concrete generator/discriminator/encoder/feature-extractor network
implementations, generator forward computation, optimizer/loss/training code,
generation/screening pipelines, private experiment notes, original images and masks,
identifying manifests, checkpoints, logs, caches and historical result files.
The interface placeholder has no forward computation.

Every shipped prose/code/config file is English and uses portable paths.
No license for the private training code or original data is granted by this release.
The source project's root license describes its upstream repository; it is not
automatically asserted as a license for these unpublished research additions.
No GitHub repository was created or published by this local assembly process.
