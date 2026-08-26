from pathlib import Path

import nibabel as nib
import numpy as np


def _lumir_learn2reg_2025_filename(sample):
    metadata = sample["metadata"]
    fixed_subject = metadata["fixed_subject_id"]
    moving_subject = metadata["moving_subject_id"]
    fixed_modality = metadata["fixed_modality_id"]
    moving_modality = metadata["moving_modality_id"]
    if fixed_modality == moving_modality or (
        fixed_modality == "0000" and moving_modality == "0001"
    ):
        return f"disp_{fixed_subject}_{moving_subject}.nii.gz"
    return (
        f"disp_{fixed_subject}_{fixed_modality}_"
        f"{moving_subject}_{moving_modality}.nii.gz"
    )


def _export_lumir_learn2reg_2025(output_dir, sample, solution):
    displacement = solution["displacement"].detach().cpu().float()
    assert displacement.ndim == 4 and displacement.shape[0] == 3, (
        "LUMIR export needs displacement shaped (3,x,y,z)"
    )
    displacement_xyzc = displacement.permute(1, 2, 3, 0).numpy()
    fixed_image = nib.load(sample["fixed_path"])
    header = fixed_image.header.copy()
    header.set_data_dtype(np.float32)
    header.set_data_shape(displacement_xyzc.shape)
    output_path = output_dir / _lumir_learn2reg_2025_filename(sample)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(
        nib.Nifti1Image(
            displacement_xyzc.astype(np.float32),
            fixed_image.affine,
            header,
        ),
        output_path,
    )


def _remind2reg_2025_filename(sample):
    metadata = sample["metadata"]
    return (
        f"disp_{metadata['fixed_subject_id']}_{metadata['fixed_modality_id']}_"
        f"{metadata['moving_subject_id']}_{metadata['moving_modality_id']}.nii.gz"
    )


def _export_remind2reg_2025(output_dir, sample, solution):
    displacement = solution["displacement"].detach().cpu().float()
    assert displacement.ndim == 4 and displacement.shape[0] == 3, (
        "ReMIND2Reg export needs displacement shaped (3,x,y,z)"
    )
    displacement_xyzc = displacement.permute(1, 2, 3, 0).numpy()
    fixed_image = nib.load(sample["fixed_path"])
    header = fixed_image.header.copy()
    header.set_data_dtype(np.float32)
    header.set_data_shape(displacement_xyzc.shape)
    output_path = output_dir / _remind2reg_2025_filename(sample)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(
        nib.Nifti1Image(
            displacement_xyzc.astype(np.float32),
            fixed_image.affine,
            header,
        ),
        output_path,
    )


def export_registration_solution(exports_cfg, artifact_dir, sample, solution):
    """write every enabled registration interchange format to an unzipped tree."""
    artifact_dir = Path(artifact_dir)
    exporters = {
        "lumir_learn2reg_2025": _export_lumir_learn2reg_2025,
        "remind2reg_2025": _export_remind2reg_2025,
    }
    for export_name, export_cfg in exports_cfg.items():
        if not export_cfg.enabled:
            continue
        exporters[export_name](
            output_dir=artifact_dir / export_cfg.output_dir,
            sample=sample,
            solution=solution,
        )
