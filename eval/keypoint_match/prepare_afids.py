import csv
import hashlib
import json
from pathlib import Path
import subprocess

import hydra
import numpy as np
from omegaconf import OmegaConf
import SimpleITK as sitk


def read_afids(path):
    """read the released ras ground-truth annotations, preserving landmark identities."""
    text = path.read_text()
    assert '# CoordinateSystem = 0' in text
    rows = list(csv.reader(line for line in text.splitlines() if not line.startswith('#')))
    ids = [row[11] for row in rows]
    points = np.array([[float(v) for v in row[1:4]] for row in rows])
    assert len(ids) == 32 and len(set(ids)) == 32
    return ids, points


@hydra.main(version_base='1.3', config_path='../../config', config_name='keypoint_match_prepare')
def main(cfg):
    """align images without landmarks; then transform held-out annotations for scoring."""
    root = Path(cfg.source_dir)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    fixed_path = root / 'mni2009c_T1w.nii.gz'
    moving_path = root / 'sub-0010_T1w.nii.gz'
    fixed = sitk.ReadImage(str(fixed_path), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(moving_path), sitk.sitkFloat32)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(cfg.threads)
    initial = sitk.CenteredTransformInitializer(fixed, moving, sitk.AffineTransform(3), sitk.CenteredTransformInitializerFilter.GEOMETRY)
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(cfg.histogram_bins)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(cfg.sampling_fraction, cfg.seed)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsGradientDescent(learningRate=cfg.learning_rate, numberOfIterations=cfg.iterations, convergenceMinimumValue=cfg.convergence_minimum, convergenceWindowSize=cfg.convergence_window)
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetShrinkFactorsPerLevel(list(cfg.shrink_factors))
    registration.SetSmoothingSigmasPerLevel(list(cfg.smoothing_sigmas_mm))
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetInitialTransform(initial, inPlace=True)
    registration.Execute(fixed, moving)
    sitk.WriteTransform(initial, str(output / 'template_to_subject_lps.tfm'))
    assert cfg.output_spacing_mm == 2.0
    grid_size = [int(round((n - 1) * spacing / cfg.output_spacing_mm)) + 1 for n, spacing in zip(fixed.GetSize(), fixed.GetSpacing())]
    grid = sitk.Image(grid_size, sitk.sitkFloat32)
    grid.SetSpacing([cfg.output_spacing_mm] * 3)
    grid.SetOrigin(fixed.GetOrigin()); grid.SetDirection(fixed.GetDirection())
    source_resampled = sitk.Resample(fixed, grid, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    sitk.WriteImage(source_resampled, str(output / 'template_common2mm.nii.gz'))
    aligned = sitk.Resample(moving, grid, initial, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    sitk.WriteImage(aligned, str(output / 'sub-0010_aligned.nii.gz'))
    source_annotations = root / 'mni2009c/tpl-MNI152NLin2009cAsym_res-01_desc-groundtruth_afids.fcsv'
    target_annotations = root / 'afids-oasis/derivatives/afids_groundtruth/sub-0010/anat/sub-0010_space-T1w_desc-groundtruth_afids.fcsv'
    ids, source_points = read_afids(source_annotations)
    target_ids, target_points = read_afids(target_annotations)
    assert ids == target_ids
    inverse = initial.GetInverse()
    flip = np.array([-1., -1., 1.])
    transformed = np.array([inverse.TransformPoint(tuple(point * flip)) for point in target_points]) * flip
    for p, q in zip(target_points, transformed):
        np.testing.assert_allclose(np.array(initial.TransformPoint(tuple(q * flip))) * flip, p, atol=1e-5)
    manifest = dict(coordinate_system='RAS_mm', selection_rule='lexicographically first released AFIDs-OASIS subject; all 32 ground-truth fiducials; selected before outcomes', preprocessing='SimpleITK image-only affine fitted on original images, internal 4/2/1 pyramid; both images linearly resampled directly to shared MNI2009cAsym 2mm grid after fitting; no GT fitting', config=OmegaConf.to_container(cfg, resolve=True), optimizer_stop=registration.GetOptimizerStopConditionDescription(), annotation_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source_annotations,target_annotations]}, source_commits={name:subprocess.check_output(['git','-C',str(root/name),'rev-parse','HEAD'],text=True).strip() for name in ['afids-oasis','mni2009c']}, pairs=[dict(id='sub-0010',source_image=str((output/'template_common2mm.nii.gz').resolve()),target_image=str((output/'sub-0010_aligned.nii.gz').resolve()),landmark_ids=ids,source_landmarks_ras_mm=source_points.tolist(),target_landmarks_ras_mm=transformed.tolist())])
    manifest['grid_protocol'] = dict(spacing_mm=list(grid.GetSpacing()), size=list(grid.GetSize()), origin_lps_mm=list(grid.GetOrigin()), direction=list(grid.GetDirection()), original_source_size=list(fixed.GetSize()), original_source_spacing_mm=list(fixed.GetSpacing()), original_target_size=list(moving.GetSize()), original_target_spacing_mm=list(moving.GetSpacing()), original_source=str(fixed_path), original_target=str(moving_path), source_and_target_same_grid=True)
    for points in (source_points, transformed):
        for point in points:
            voxel = np.array(grid.TransformPhysicalPointToContinuousIndex(tuple(point * flip)))
            assert np.all((voxel >= 0) & (voxel <= np.array(grid.GetSize()) - 1))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()
