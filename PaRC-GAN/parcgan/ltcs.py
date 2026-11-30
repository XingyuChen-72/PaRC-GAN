"""LTCS from externally supplied independent evaluator outputs and frozen features."""
import numpy as np
from scipy.spatial.distance import pdist
from parcgan.metrics import IndependentSymptomReference, harmonic_ltcs, mmd_biased, novelty_component

def validate_ltcs_parameters(config):
    parameters = config.get("ltcs", {})
    for key in ("m", "lgr", "lrr", "minimum_evidence", "schedule_seed", "postprocessing"):
        if parameters.get(key) is None:
            raise ValueError(f"independent LTCS configuration is not defined: {key}")
    if any(not isinstance(parameters[k], int) or parameters[k] < 1 for k in ("m", "lgr", "lrr")):
        raise ValueError("positive integer MMD sample/repetition counts required")
    if parameters["minimum_evidence"] <= 0:
        raise ValueError("minimum lesion evidence must be positive")
    post = parameters["postprocessing"]
    if not 0 < post["leaf_threshold"] < 1 or not 0 < post["lesion_threshold"] < 1 or post["min_component_pixels"] < 1:
        raise ValueError("invalid frozen evaluator postprocessing")
    return parameters


def validate_independent_roles(evaluator_rows, reference_rows, train_rows=()):
    for rows, role in ((evaluator_rows, "eval-dev"), (reference_rows, "metric-ref")):
        if not rows or any(r["partition"] != role for r in rows):
            raise ValueError(f"independent branch requires nonempty {role} rows only")
    if any(r.get("partition", "pool") != "pool" for r in train_rows):
        raise ValueError("LTCS novelty training references must be the current pool episode")
    sets = [set(r["sha256"] for r in rows) for rows in (evaluator_rows, reference_rows, train_rows)]
    groups = [set(r["leaf_group_id"] for r in rows) for rows in (evaluator_rows, reference_rows, train_rows)]
    for i in range(3):
        for j in range(i + 1, 3):
            if sets[i] & sets[j] or groups[i] & groups[j]:
                raise ValueError("independent evaluator/reference/episode identity or leaf-group leakage")


def frozen_schedules(reference_count, m, lgr, lrr, seed):
    if reference_count < 2 * m:
        raise ValueError("each class needs at least 2*m distinct metric-reference images")
    gr_rng, rr_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    return {"gr_reference": np.stack([gr_rng.choice(reference_count, m, replace=False) for _ in range(lgr)]),
            "rr_reference": np.stack([rr_rng.choice(reference_count, 2 * m, replace=False) for _ in range(lrr)])}


def calibrate_reference(rows, extracted, classes, parameters, kappa):
    if not extracted["valid_masks"].all() or not np.isfinite(extracted["attributes"]).all():
        raise ValueError("reference evaluator missed leaf/lesion evidence; inspect evaluator validation before LTCS calibration")
    labels = np.array([classes.index(r["class_name"]) for r in rows])
    IndependentSymptomReference().fit(extracted["attributes"], labels, [r["image_id"] for r in rows], kappa)
    metadata, arrays = {}, {}
    m = parameters["m"]
    for label, class_name in enumerate(classes):
        selected = np.flatnonzero(labels == label)
        if len(selected) < max(3, 2 * m):
            raise ValueError("metric reference must support both explicit LOO and disjoint RR draws")
        features = extracted["details"][selected]
        distances = pdist(features)
        bandwidth = float(np.median(distances))
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("degenerate real-reference bandwidth")
        schedule = frozen_schedules(len(selected), m, parameters["lgr"], parameters["lrr"], parameters["schedule_seed"] + label * 100)
        rr = [mmd_biased(features[idx[:m]], features[idx[m:]], bandwidth) for idx in schedule["rr_reference"]]
        metadata[class_name] = {"bandwidth": bandwidth, "rr_mmd_median": float(np.median(rr)),
            "rr_mmd_draws": rr, "reference_count": len(selected), "reference_indices": selected.tolist()}
        arrays[f"gr_{label}"] = schedule["gr_reference"]
        arrays[f"rr_{label}"] = schedule["rr_reference"]
    return metadata, arrays


def evaluate_ltcs_set(rows, generated, train_rows, train_features, reference, reference_metadata, schedules, parameters, classes, kappa):
    labels = np.asarray([classes.index(r["class_name"]) for r in rows])
    train_labels = np.asarray([classes.index(r["class_name"]) for r in train_rows])
    ref_rows = reference_metadata["source_rows"]
    ref_labels = np.asarray([classes.index(r["class_name"]) for r in ref_rows])
    symptom = IndependentSymptomReference().fit(reference["attributes"], ref_labels, [r["image_id"] for r in ref_rows], kappa)
    symptom_scores = np.zeros(len(rows))
    valid = generated["valid_masks"]
    if valid.any():
        symptom_scores[valid] = symptom.scores(generated["attributes"][valid], labels[valid])
    per_class = {}
    for label, class_name in enumerate(classes):
        selected = np.flatnonzero(labels == label)
        reference_indices = np.flatnonzero(ref_labels == label)
        train_indices = np.flatnonzero(train_labels == label)
        if len(selected) < parameters["m"] or not len(train_indices):
            raise ValueError("insufficient realized generated counts for frozen LTCS m; no replacement or threshold relaxation")
        meta = reference_metadata["class_calibration"][class_name]
        random = np.random.default_rng(parameters["schedule_seed"] + label * 100 + 2)
        gr, generated_schedule = [], []
        for ref_index in schedules[f"gr_{label}"]:
            positions = random.choice(len(selected), parameters["m"], replace=False)
            generated_schedule.append(selected[positions].tolist())
            gr.append(mmd_biased(generated["details"][selected[positions]], reference["details"][reference_indices[ref_index]], meta["bandwidth"]))
        gr_median = float(np.median(gr))
        detail_score = min(1., (meta["rr_mmd_median"] + 1e-6) / (gr_median + 1e-6))
        distances_g = np.clip(1 - generated["whole"][selected] @ train_features[train_indices].T, 0, 2).min(1)
        distances_r = np.clip(1 - reference["whole"][reference_indices] @ train_features[train_indices].T, 0, 2).min(1)
        novelty = novelty_component(distances_g, distances_r)
        components = [float(generated["validity"][selected].mean()), float(symptom_scores[selected].mean()), detail_score, novelty["score"]]
        per_class[class_name] = {"count": len(selected), "absent_lesion_outputs": int((~valid[selected]).sum()),
            "s_sup": components[0], "s_sym": components[1], "s_det": components[2], "s_nov": components[3],
            "ltcs": float(harmonic_ltcs(np.asarray(components))), "novelty": novelty,
            "mmd_gr_draws": gr, "mmd_gr_median": gr_median, "generated_draw_indices": generated_schedule}
    return {"macro_ltcs": float(np.mean([r["ltcs"] for r in per_class.values()])), "per_class": per_class,
            "per_image": [dict(row, symptom_score=float(symptom_scores[i])) for i, row in enumerate(generated["diagnostics"])]}
