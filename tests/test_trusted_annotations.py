"""check released landmarks and initial transforms without images or meshes."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from utils.scripts.preprocess_trusted import OFFICIAL_FOLDS, load_landmarks, load_transform


def similarity_transform(moving, fixed):
    """independently reproduce VTK's rotation and rms-radius similarity scale."""
    moving_center, fixed_center = moving.mean(axis=0), fixed.mean(axis=0)
    x, y = moving - moving_center, fixed - fixed_center
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ correction @ u.T
    scale = np.linalg.norm(y) / np.linalg.norm(x)
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = fixed_center - scale * rotation @ moving_center
    return transform


def validate_annotations(root):
    """reproduce Table 2 and audit noiseless initialization for all 59 pairs."""
    root = Path(root)
    report = {"landmark_agreement": {}, "initialization": {}}
    expected_means = {
        "CT": [1.82, 2.84, 2.93, 2.10, 2.38, 3.55, 2.81],
        "US": [2.23, 2.64, 3.34, 2.77, 2.89, 3.78, 3.36],
    }
    expected_stds = {
        "CT": [1.65, 1.81, 2.40, 1.27, 1.75, 2.64, 1.88],
        "US": [1.64, 1.98, 2.50, 2.03, 2.15, 2.55, 2.73],
    }
    for modality, expected_count in (("CT", 96), ("US", 59)):
        base = root / f"{modality}_DATA/{modality}_landmarks"
        paths = sorted((base / f"GT_estimated_ldks{modality}").glob("*.txt"))
        assert len(paths) == expected_count
        distances = []
        for path in paths:
            kidney = path.name.split("_")[0]
            a = load_landmarks(base / f"Annotator1/{kidney}1_ldk{modality}.txt")
            b = load_landmarks(base / f"Annotator2/{kidney}2_ldk{modality}.txt")
            gt = load_landmarks(path)
            np.testing.assert_allclose(gt, (a + b) / 2, atol=1e-4)
            distances.append(np.linalg.norm(a - gt, axis=1))
        means = np.mean(distances, axis=0)
        stds = np.std(distances, axis=0, ddof=1)
        # The table uses two decimals, with some truncated rather than rounded.
        np.testing.assert_allclose(means, expected_means[modality], atol=0.011, rtol=0)
        np.testing.assert_allclose(stds, expected_stds[modality], atol=0.011, rtol=0)
        report["landmark_agreement"][modality] = {"n_kidneys": len(paths), "mean_mm": means.tolist(), "sample_std_mm": stds.tolist()}
    cases = []
    matrix_errors = []
    for fold, kidneys in enumerate(OFFICIAL_FOLDS, 1):
        for kidney in kidneys:
            ct = load_landmarks(root / f"CT_DATA/CT_landmarks/GT_estimated_ldksCT/{kidney}_ldkCT.txt")
            us = load_landmarks(root / f"US_DATA/US_landmarks/GT_estimated_ldksUS/{kidney}_ldkUS.txt")
            initial = load_transform(root / f"Initial_Transforms_from_noisy_landmarks/ldks_transforms_std0.0/{kidney}Tinit0.txt")
            recovered = similarity_transform(us[[2, 3, 4]], ct[[2, 3, 4]])
            matrix_errors.append(float(np.max(np.abs(recovered - initial))))
            np.testing.assert_allclose(recovered, initial, atol=5e-4, rtol=0)
            cases.append({
                "kidney_id": kidney, "official_fold": fold,
                "ct_space_tre_mm": float(np.linalg.norm(nib.affines.apply_affine(initial, us[0]) - ct[0])),
                "us_space_tre_mm": float(np.linalg.norm(nib.affines.apply_affine(np.linalg.inv(initial), ct[0]) - us[0])),
            })
    report["initialization"] = {"max_matrix_error": max(matrix_errors), "cases": cases}
    for space in ("ct", "us"):
        means = [float(np.mean([r[f"{space}_space_tre_mm"] for r in cases if r["official_fold"] == f])) for f in range(1, 6)]
        report["initialization"][f"{space}_space_fold_means_mm"] = means
        report["initialization"][f"{space}_space_fold_mean_mm"] = float(np.mean(means))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = validate_annotations(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Validated Table 2 and all 59 initialization matrices; report: {args.output}")


if __name__ == "__main__":
    main()
