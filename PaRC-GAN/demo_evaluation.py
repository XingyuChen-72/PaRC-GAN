"""Deterministic synthetic LTCS demo. No images, checkpoints or downloads."""
import argparse
import json
from pathlib import Path
import numpy as np
from parcgan.classification import classification_metrics
from parcgan.ltcs import calibrate_reference, evaluate_ltcs_set, validate_ltcs_parameters
from parcgan.metrics import candidate_alignment, support_validity
from parcgan.quality import fid_from_features, kid_unbiased
from parcgan.statistics import crossed_paired_bootstrap, holm_adjust


def synthetic_inputs(config):
    rng = np.random.default_rng(config["seed"])
    count = config["num_classes"]
    classes = [f"class_{i}" for i in range(count)]
    centers = rng.normal(size=(count, 9))
    feature_centers = rng.normal(size=(count, 12))

    def make(n, role):
        labels = np.repeat(np.arange(count), n)
        rows = [{"image_id": f"synthetic_{role}_{i}", "class_name": classes[c]} for i, c in enumerate(labels)]
        whole = feature_centers[labels] + rng.normal(scale=0.6, size=(len(labels), 12))
        whole /= np.linalg.norm(whole, axis=1, keepdims=True)
        attributes = centers[labels] + rng.normal(scale=0.7, size=(len(labels), 9))
        details = rng.normal(size=(len(labels), 10))
        return rows, {"whole": whole, "attributes": attributes, "details": details,
                      "valid_masks": np.ones(len(labels), dtype=bool)}

    reference_rows, reference = make(config["reference_per_class"], "metric_ref")
    train_rows, train = make(config["train_per_class"], "train")
    generated_rows, generated = make(config["generated_per_class"], "generated")
    n = len(generated_rows)
    leaf = np.zeros((n, 32, 32))
    leaf[:, 3:29, 3:29] = 0.98
    lesion = np.zeros_like(leaf)
    lesion[:, 10:20, 10:20] = rng.uniform(0.6, 1.0, size=(n, 10, 10))
    lesion[:, :2, :2] = 0.5
    support = np.zeros_like(leaf)
    support[:, 8:22, 8:22] = 1.0
    # Keep one absent-lesion output in the set with zero symptom/detail sentinels.
    lesion[0] = 0.0
    generated["valid_masks"][0] = False
    generated["attributes"][0] = np.nan
    generated["details"][0] = 0.0
    generated["validity"] = support_validity(leaf, lesion, config["ltcs"]["minimum_evidence"])
    alignment, _ = candidate_alignment(support, lesion)
    generated["diagnostics"] = [{"image_id": row["image_id"], "csa": float(alignment[i]),
                                  "leak": float(1-alignment[i])} for i, row in enumerate(generated_rows)]
    return classes, reference_rows, reference, train_rows, train, generated_rows, generated


def run(config):
    parameters = validate_ltcs_parameters(config)
    classes, ref_rows, reference, train_rows, train, rows, generated = synthetic_inputs(config)
    metadata, schedules = calibrate_reference(ref_rows, reference, classes, parameters, config["kappa"])
    result = evaluate_ltcs_set(rows, generated, train_rows, train["whole"], reference,
                              {"source_rows": ref_rows, "class_calibration": metadata},
                              schedules, parameters, classes, config["kappa"])
    rng = np.random.default_rng(config["seed"] + 10)
    labels = np.tile(np.arange(config["num_classes"]), 20)
    groups = np.repeat(np.arange(20), config["num_classes"])
    shape = (4, 2, len(labels))
    a, b = np.broadcast_to(labels, shape).copy(), np.broadcast_to(labels, shape).copy()
    for predictions, error in ((a, 0.15), (b, 0.3)):
        change = rng.random(shape) < error
        predictions[change] = rng.integers(config["num_classes"], size=int(change.sum()))
    stats = crossed_paired_bootstrap(labels, a, b, groups,
                                    replicates=config["bootstrap"]["replicates"],
                                    seed=config["bootstrap"]["seed"], num_classes=len(classes))
    # Both contrasts use the same label/group universe and paired seed positions.
    second = crossed_paired_bootstrap(labels, a, np.roll(b, 1, axis=-1), groups,
                                     replicates=config["bootstrap"]["replicates"],
                                     seed=config["bootstrap"]["seed"], num_classes=len(classes))
    adjusted = holm_adjust([stats["p_two_sided"], second["p_two_sided"]])
    return {"status": "SYNTHETIC DEMONSTRATION - NOT PAPER RESULTS", "seed": config["seed"],
            "ltcs": result, "quality_on_synthetic_features": {
                "fid": fid_from_features(reference["whole"], generated["whole"]),
                "kid": kid_unbiased(reference["whole"], generated["whole"])},
            "classification_example": classification_metrics(labels, a[0, 0], len(classes)),
            "statistics": {"delta_macro_f1_ci95": stats["ci95"],
                           "bootstrap_two_sided_tail_p": stats["p_two_sided"],
                           "holm_adjusted_p": adjusted.tolist(),
                           "replicates": config["bootstrap"]["replicates"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/demo.json")
    parser.add_argument("--output", type=Path, help="Optional JSON destination, e.g. ./results/demo.json")
    args = parser.parse_args()
    report = run(json.loads(args.config.read_text(encoding="utf-8")))
    print(report["status"])
    print("class         S_sup    S_sym    S_det    S_nov     LTCS")
    for name, values in report["ltcs"]["per_class"].items():
        print(f"{name:12s} " + " ".join(f"{values[key]:8.4f}" for key in ("s_sup", "s_sym", "s_det", "s_nov", "ltcs")))
    print(f"Macro LTCS: {report['ltcs']['macro_ltcs']:.4f}")
    print("Paired crossed-cluster bootstrap:", json.dumps(report["statistics"]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
