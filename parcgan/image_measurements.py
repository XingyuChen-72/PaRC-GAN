"""Optional measurements of externally supplied images and independent evaluator maps."""
import cv2
import numpy as np
EPS = 1e-6

def components(mask):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(np.uint8(mask > 0), 8)
    return labels, stats[1:], centers[1:]


def geometry(leaf, lesion):
    leaf = np.asarray(leaf) > 0
    lesion = np.asarray(lesion) > 0
    if leaf.shape != lesion.shape or not leaf.any() or not lesion.any():
        raise ValueError("nonempty aligned leaf and lesion masks are required")
    if (lesion & ~leaf).any():
        raise ValueError("lesion mask extends outside complete leaf mask")
    labels, stats, _ = components(lesion)
    areas, irregularities = [], []
    for index, stat in enumerate(stats, 1):
        contours, _ = cv2.findContours(np.uint8(labels == index), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = sum(cv2.arcLength(c, True) for c in contours)
        # Pixel-area discretization can yield circularity slightly above one
        # for tiny objects; clip only that numerical edge case.
        component_area = float(stat[cv2.CC_STAT_AREA])
        irregularities.append(np.clip(1 - 4 * np.pi * component_area / (perimeter**2 + EPS), 0, 1))
        areas.append(float(stat[cv2.CC_STAT_AREA]))
    return np.array([lesion.sum() / leaf.sum(), 1e4 * len(stats) / leaf.sum(),
                     np.average(irregularities, weights=areas)])


def descriptor(rgb, leaf, lesion):
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.max() > 1:
        rgb = rgb / 255.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    values = lab[np.asarray(lesion) > 0]
    return np.concatenate([geometry(leaf, lesion), values.mean(0), values.std(0)]).astype(np.float64)

def postprocess_masks(leaf_probability, lesion_probability, postprocessing):
    leaf = leaf_probability >= postprocessing["leaf_threshold"]
    lesion = lesion_probability >= postprocessing["lesion_threshold"]
    count, components, stats, _ = cv2.connectedComponentsWithStats(np.uint8(lesion), 8)
    retained = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= postprocessing["min_component_pixels"]]
    # Do not clip lesion evidence to leaf support: this would erase the spatial
    # failures that Ssup and CSA/Leak are meant to measure independently.
    return leaf, np.isin(components, retained)


def measured_descriptor(rgb, leaf, lesion):
    """Measure visible evidence, including evidence outside predicted leaf."""
    if not leaf.any() or not lesion.any():
        return None
    result = descriptor(rgb, np.ones_like(leaf), lesion)
    result[:2] *= leaf.size / leaf.sum()
    return result
