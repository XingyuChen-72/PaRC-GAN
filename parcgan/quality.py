"""FID and KID kernels on externally supplied frozen features."""
import numpy as np

def fid_from_features(real, generated, covariance_divisor="N"):
    """Exact low-rank trace identity; avoids a singular 2048x2048 sqrtm.

    The pinned NVIDIA implementation uses population covariance (division by
    N). Sample covariance is available only as an explicit different convention.
    """
    real, generated = np.asarray(real, dtype=np.float64), np.asarray(generated, dtype=np.float64)
    if real.ndim != 2 or generated.ndim != 2 or real.shape[1] != generated.shape[1] or min(len(real), len(generated)) < 2:
        raise ValueError("FID requires aligned features with at least two samples per set")
    if not np.isfinite(real).all() or not np.isfinite(generated).all():
        raise ValueError("FID features must be finite")
    if covariance_divisor not in {"N", "N-1"}:
        raise ValueError("unknown FID covariance convention")
    dr, dg = len(real), len(generated)
    if covariance_divisor == "N-1":
        dr, dg = dr - 1, dg - 1
    xr, xg = real-real.mean(0), generated-generated.mean(0)
    cross = xr @ xg.T / np.sqrt(dr*dg)
    trace_sqrt = np.linalg.svd(cross, compute_uv=False).sum()
    mean_distance = np.square(real.mean(0)-generated.mean(0)).sum()
    value = mean_distance + np.square(xr).sum()/dr + np.square(xg).sum()/dg - 2*trace_sqrt
    if value < -1e-7:
        raise ValueError("unexpected negative FID beyond floating-point tolerance")
    return float(max(0., value))


def kid_unbiased(real, generated):
    real, generated = np.asarray(real, dtype=np.float64), np.asarray(generated, dtype=np.float64)
    if real.ndim != 2 or generated.ndim != 2 or real.shape[1] != generated.shape[1] or min(len(real), len(generated)) < 2:
        raise ValueError("KID requires at least two aligned features per set")
    dimension = real.shape[1]
    xx = (real @ real.T / dimension + 1)**3
    yy = (generated @ generated.T / dimension + 1)**3
    xy = (real @ generated.T / dimension + 1)**3
    # An unbiased finite-sample KID may be negative; do not clip it to zero.
    return float((xx.sum()-np.trace(xx))/(len(real)*(len(real)-1)) +
                 (yy.sum()-np.trace(yy))/(len(generated)*(len(generated)-1)) - 2*xy.mean())
