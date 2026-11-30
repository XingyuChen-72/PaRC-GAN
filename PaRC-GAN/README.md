# PaRC-GAN: Prior-aware region-controllable lesion generation and trustworthiness-oriented augmentation for few-shot crop disease recognition

**Xingyu Chen, Hua Yang\***  
College of Information Science and Engineering, Shanxi Agricultural University  
\*Corresponding author

Manuscript prepared for submission to *Computers and Electronics in Agriculture*.

## Overview

PaRC-GAN investigates prior-aware, region-controllable lesion generation and trustworthiness-oriented augmentation for few-shot crop disease recognition. This repository provides a review-stage release of the independent evaluation protocol and statistical analysis tools accompanying the manuscript.

**The complete generator training code and model weights will be made publicly available upon acceptance of the paper.** During review, this release includes the evaluation and analysis components described below. Core network implementations, generator forward computation, training loops, loss optimization, and model checkpoints are not included. The generator interface in `interfaces/generator.py` is a nonfunctional placeholder that documents input and output shapes.

## Available components

- **Independent LTCS evaluation:** reference calibration, the four component scores, class-level aggregation, and macro LTCS. The components assess support validity (`S_sup`), symptom consistency (`S_sym`), detail consistency (`S_det`), and novelty (`S_nov`).
- **Statistical analysis:** paired crossed-cluster bootstrap confidence intervals, Holm correction for multiple comparisons, and block-aware quality-utility correlation analysis.
- **Additional evaluation metrics:** feature-based FID and KID, as well as classification accuracy, macro precision, macro recall, macro F1, and confusion matrices.
- **Configuration parameters:** an example configuration specifying evaluation sample counts, resampling schedules, thresholds, random seeds, and relative data/output paths.
- **Synthetic demonstration:** a standalone script that constructs random arrays in memory and runs without external datasets, pretrained weights, or GPU access.

The current configuration in `configs/demo.json` is intended for demonstration. Its values should not be interpreted as the frozen experimental settings used to obtain the manuscript results. This review release supports inspection of the numerical evaluation protocol; it does not reproduce generator training or the complete experimental results.

## Repository structure

```text
PaRC-GAN/
├── README.md
├── requirements.txt
├── requirements-images.txt        # Optional image-measurement dependencies
├── demo_evaluation.py             # Self-contained synthetic evaluation
├── evaluate_statistics.py         # Analysis of supplied paired predictions
├── audit_release.py               # Release-content and checksum checks
├── MANIFEST.json                  # SHA-256 file checksums
├── configs/
│   └── demo.json                  # Demonstration parameters
├── interfaces/
│   └── generator.py               # Shape contract; implementation withheld
├── parcgan/
│   ├── metrics.py                 # LTCS component kernels
│   ├── symptom_reference.py       # Reference fitting and LOO calibration
│   ├── ltcs.py                    # Independent calibration and aggregation
│   ├── image_measurements.py      # Optional external image/map measurements
│   ├── quality.py                 # Feature-based FID and KID
│   ├── classification.py          # Metrics on supplied class predictions
│   └── statistics.py              # Bootstrap and multiplicity correction
├── docs/
│   ├── EVALUATION.md              # Array schemas and numerical conventions
│   └── RELEASE_SCOPE.md           # Included and excluded material
├── tests/
│   └── test_evaluation.py
├── data/
│   └── README.md
└── results/
    └── README.md
```

## Datasets

The study uses **PlantVillage** and **PlantDoc**, both publicly available crop disease image datasets. Original dataset images are not redistributed in this repository, and this release does not provide raw-data downloads. Please obtain the datasets independently from their respective official sources and follow the applicable usage terms and attribution requirements.

For local data preparation, the following relative directory organization is recommended:

```text
data/
├── README.md
├── PlantVillage/
│   └── images/
│       ├── <class_name_1>/
│       │   ├── <image_001>.jpg
│       │   └── ...
│       └── <class_name_2>/
│           └── ...
├── PlantDoc/
│   └── images/
│       ├── <class_name_1>/
│       │   ├── <image_001>.jpg
│       │   └── ...
│       └── <class_name_2>/
│           └── ...
└── evaluation/
    ├── annotations/              # Independently prepared evaluation annotations
    ├── manifests/                # Role assignments and leaf-group identifiers
    ├── features/                 # Externally extracted frozen features
    └── predictions.npz           # Supplied paired classifier predictions
```

This is a suggested local organization, not an automatic dataset-loading interface. Preserve any official split information when preparing local files. The numerical evaluation functions consume supplied arrays and metadata, as documented in [EVALUATION.md](docs/EVALUATION.md). Real-data evaluation additionally requires independent evaluator outputs and compatible frozen features, which are not bundled with this release. Keep evaluator-development, metric-reference, and episode-training data disjoint by image identity and leaf group.

**No dataset preparation is required to run the synthetic demonstration.**

## Installation

Use Python 3.11 or newer. The numerical demonstration runs on CPU.

From the repository root, install the dependencies:

```bash
pip install -r requirements.txt
```

Optional dependencies for the image-measurement utilities can be installed separately:

```bash
pip install -r requirements-images.txt
```

## Run the synthetic demonstration

```bash
python demo_evaluation.py
```

The script prints all four LTCS components, class-level and macro LTCS, bootstrap confidence intervals, and Holm-adjusted example comparisons. Inputs are generated in memory using fixed random seeds. No images, checkpoints, or external services are accessed.

To save the complete report, including feature-based quality and classification examples:

```bash
python demo_evaluation.py --output ./results/demo.json
```

**All demonstration outputs are synthetic examples and must not be reported as manuscript results.** The demo uses 200 bootstrap replicates for speed; the statistical analysis function defaults to 2,000. Formal analysis should follow the prespecified manuscript protocol and comparison family.

To verify the numerical tests and release integrity:

```bash
python -m unittest discover -s tests -v
python audit_release.py
```

## Statistical analysis of supplied predictions

For paired prediction arrays stored in an NPZ file:

```bash
python evaluate_statistics.py ./data/evaluation/predictions.npz --num-classes 5 --replicates 2000
```

The file must contain `labels`, `test_groups`, `predictions_a`, and `predictions_b`. Prediction arrays have shape `[episodes, paired_seeds, test_images]`. Bootstrap sampling preserves method pairing and leaf-group structure; classifier seeds are not treated as independent sampling units. Holm correction must be applied to the complete prespecified comparison family. See [EVALUATION.md](docs/EVALUATION.md) for input contracts and the interpretation of the bootstrap tail-probability estimate.

## Citation

If you use this work, please cite the associated paper. The entry below is a placeholder; replace the publication fields with the final bibliographic information when available.

```bibtex
@article{chen_parcgan,
  title   = {{PaRC-GAN}: Prior-aware region-controllable lesion generation and trustworthiness-oriented augmentation for few-shot crop disease recognition},
  author  = {Chen, Xingyu and Yang, Hua},
  journal = {Computers and Electronics in Agriculture},
  year    = {YEAR},
  volume  = {VOLUME},
  pages   = {ARTICLE_NUMBER},
  doi     = {DOI}
}
```
