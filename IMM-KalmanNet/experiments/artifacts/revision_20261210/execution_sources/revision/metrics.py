"""Common per-trajectory metrics. Never conflate an L2 norm with RMSE."""
import numpy as np


def trajectory_metrics(truth_xy, estimate_xy, skip=0):
    truth = np.asarray(truth_xy, dtype=float)
    estimate = np.asarray(estimate_xy, dtype=float)
    if truth.shape != estimate.shape or truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError('Expected equal (time, 2) position arrays')
    if not 0 <= skip < len(truth) or not np.isfinite(truth).all() or not np.isfinite(estimate).all():
        raise ValueError('Invalid samples or initialization exclusion')
    error = estimate[skip:] - truth[skip:]
    mse = np.mean(error**2, axis=0)
    return dict(samples=len(error), rmse_x_m=float(np.sqrt(mse[0])),
                rmse_y_m=float(np.sqrt(mse[1])),
                rmse_position_m=float(np.sqrt(mse.sum())),
                legacy_l2_x_m=float(np.linalg.norm(error[:, 0])),
                legacy_l2_y_m=float(np.linalg.norm(error[:, 1])),
                peak_position_error_m=float(np.linalg.norm(error, axis=1).max()))
