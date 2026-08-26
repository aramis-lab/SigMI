import nibabel as nib
import numpy as np

from eval.registration.remind2reg_2025_upstream.utils import (
    compute_tre,
    jacobian_determinant,
)


REQUIRED_SAMPLE_KEYS = (
    "metadata",
    "reference_landmarks",
    "target_landmarks",
)
CURVE_METRIC = "remind2reg_2025_tre_mean_mm"


def _landmarks_xyz(landmarks):
    values = np.asarray(landmarks, dtype=np.float64)
    assert values.ndim == 2 and values.shape[1] == 3, (
        "ReMIND2Reg landmarks must be shaped (n,3)"
    )
    return values


def _displacement_xyzc(displacement):
    assert displacement.ndim == 4 and displacement.shape[0] == 3, (
        "ReMIND2Reg displacement must be shaped (3,x,y,z)"
    )
    return displacement.detach().cpu().double().permute(1, 2, 3, 0).numpy()


def _spacing_xyz(path):
    return nib.load(path).header.get_zooms()[:3]


def evaluate(sample, displacement):
    """evaluate one field with the publisher's ReMIND2Reg implementation."""
    displacement_xyzc = _displacement_xyzc(displacement)
    metadata = sample["metadata"]
    tre = compute_tre(
        _landmarks_xyz(metadata["reference_landmarks"]),
        _landmarks_xyz(metadata["target_landmarks"]),
        displacement_xyzc,
        _spacing_xyz(sample["fixed_path"]),
        _spacing_xyz(sample["moving_path"]),
    )
    jac_det = (
        jacobian_determinant(
            displacement_xyzc[np.newaxis].transpose((0, 4, 1, 2, 3))
        )
        + 3
    ).clip(0.000000001, 1000000000)
    log_jac_det = np.log(jac_det)
    num_foldings = (jac_det <= 0).astype(float).sum()
    return {
        "remind2reg_2025_tre_mean_mm": float(tre.mean()),
        "remind2reg_2025_tre_detailed_mm": tre.tolist(),
        "remind2reg_2025_n_landmarks": int(len(tre)),
        "remind2reg_2025_log_jac_det_std": float(log_jac_det.std()),
        "remind2reg_2025_num_foldings": float(num_foldings),
    }


def aggregate(rows):
    """aggregate case metrics exactly like the publisher evaluator."""
    assert len(rows) > 0, "ReMIND2Reg evaluation needs at least one sample"
    metric_names = (
        "remind2reg_2025_tre_mean_mm",
        "remind2reg_2025_log_jac_det_std",
        "remind2reg_2025_num_foldings",
    )
    results = {}
    for metric_name in metric_names:
        values = np.asarray([row[metric_name] for row in rows])
        results[f"{metric_name}_mean"] = float(values.mean())
        results[f"{metric_name}_std"] = float(values.std())
        results[f"{metric_name}_quantile_30"] = float(
            np.quantile(values, 0.3)
        )
    return results
