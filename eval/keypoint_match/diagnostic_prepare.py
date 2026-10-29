from pathlib import Path
import json
import hashlib
import time

import hydra
import nibabel as nib
import numpy as np
from omegaconf import OmegaConf
from scipy import ndimage
import SimpleITK as sitk

from eval.keypoint_match.prepare_afids import read_afids
from eval.keypoint_match.core import voxel_to_world, world_to_voxel


def foreground(image, cfg):
    """make a deterministic image-only filled foreground mask, not a brain segmentation."""
    mask = sitk.OtsuThreshold(image, 0, 1, cfg.histogram_bins)
    mask = sitk.BinaryMorphologicalClosing(mask, [cfg.closing_radius] * 3)
    array = sitk.GetArrayFromImage(mask) > 0
    labels, count = ndimage.label(array)
    assert count > 0
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    array = ndimage.binary_fill_holes(labels == sizes.argmax())
    result = sitk.GetImageFromArray(array.astype(np.uint8)); result.CopyInformation(image)
    return result


def fit(fixed, moving, initial, cfg, fixed_mask=None, moving_mask=None):
    """fit an image-only transform using the frozen optimizer recipe."""
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(cfg.histogram_bins)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(cfg.sampling_fraction, cfg.seed)
    if fixed_mask is not None:
        registration.SetMetricFixedMask(fixed_mask); registration.SetMetricMovingMask(moving_mask)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsGradientDescent(learningRate=cfg.learning_rate, numberOfIterations=cfg.iterations, convergenceMinimumValue=cfg.convergence_minimum, convergenceWindowSize=cfg.convergence_window)
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetShrinkFactorsPerLevel(list(cfg.shrink_factors))
    registration.SetSmoothingSigmasPerLevel(list(cfg.smoothing_sigmas_mm))
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetInitialTransform(initial, inPlace=True)
    registration.Execute(fixed, moving)
    return initial, dict(metric=registration.GetMetricValue(),stop=registration.GetOptimizerStopConditionDescription())


@hydra.main(version_base='1.3', config_path='../../config', config_name='keypoint_diagnostic')
def main(cfg):
    """prepare an alignment without reading landmark coordinates until fitting finishes."""
    started = time.perf_counter()
    root = Path(cfg.source_dir); out = Path(cfg.output_root) / cfg.subject_id / cfg.alignment
    out.mkdir(parents=True, exist_ok=False)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(cfg.threads)
    fixed_path = root / 'mni2009c_T1w.nii.gz'; moving_path = root / f'{cfg.subject_id}_T1w.nii.gz'
    fixed = sitk.ReadImage(str(fixed_path), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(moving_path), sitk.sitkFloat32)
    if cfg.alignment == 'original' and cfg.subject_id == 'sub-0010':
        transform = sitk.ReadTransform(str(root / 'prepared_sub0010/template_to_subject_lps.tfm'))
        aligned = sitk.ReadImage(str(root / 'prepared_sub0010/sub-0010_aligned.nii.gz'), sitk.sitkFloat32)
        stages = ['reused original image and transform']
    else:
        if cfg.alignment == 'original':
            initial = sitk.CenteredTransformInitializer(fixed,moving,sitk.AffineTransform(3),sitk.CenteredTransformInitializerFilter.GEOMETRY)
            transform, stats = fit(fixed,moving,initial,cfg); stages=[stats]
        else:
            assert cfg.alignment == 'rigid_affine_masked'
            fm, mm = foreground(fixed,cfg.mask), foreground(moving,cfg.mask)
            rigid = sitk.CenteredTransformInitializer(fm,mm,sitk.Euler3DTransform(),sitk.CenteredTransformInitializerFilter.MOMENTS)
            rigid, rigid_stats = fit(fixed,moving,rigid,cfg,fm,mm)
            affine = sitk.AffineTransform(3)
            affine.SetCenter(rigid.GetCenter()); affine.SetMatrix(rigid.GetMatrix()); affine.SetTranslation(rigid.GetTranslation())
            transform, affine_stats = fit(fixed,moving,affine,cfg,fm,mm)
            stages=[rigid_stats,affine_stats]
        aligned = sitk.Resample(moving,fixed,transform,sitk.sitkLinear,0.,sitk.sitkFloat32)
    sitk.WriteImage(aligned,str(out/'aligned.nii.gz'))
    sitk.WriteTransform(transform,str(out/'template_to_subject_lps.tfm'))
    mask = foreground(aligned,cfg.mask)
    array = sitk.GetArrayFromImage(mask)
    margin = cfg.mask.boundary_margin
    for axis in range(3):
        low=[slice(None)]*3; low[axis]=slice(0,margin);array[tuple(low)]=0
        high=[slice(None)]*3;high[axis]=slice(-margin,None);array[tuple(high)]=0
    mask=sitk.GetImageFromArray(array);mask.CopyInformation(aligned);sitk.WriteImage(mask,str(out/'candidate_mask.nii.gz'))
    source_ann=root/'mni2009c/tpl-MNI152NLin2009cAsym_res-01_desc-groundtruth_afids.fcsv'
    target_ann=root/f'afids-oasis/derivatives/afids_groundtruth/{cfg.subject_id}/anat/{cfg.subject_id}_space-T1w_desc-groundtruth_afids.fcsv'
    ids,source=read_afids(source_ann); ids2,truth_native=read_afids(target_ann);assert ids==ids2
    flip=np.array([-1.,-1.,1.]); inverse=transform.GetInverse()
    truth=np.array([inverse.TransformPoint(tuple(p*flip)) for p in truth_native])*flip
    back=np.array([transform.TransformPoint(tuple(p*flip)) for p in truth])*flip
    np.testing.assert_allclose(back,truth_native,atol=1e-5)
    nii=nib.load(out/'aligned.nii.gz'); xyz=world_to_voxel(truth,nii.affine)
    assert ((xyz>=0)&(xyz<=np.array(nii.shape)-1)).all()
    np.testing.assert_allclose(voxel_to_world(xyz,nii.affine),truth,atol=1e-10)
    source_native=np.array([transform.TransformPoint(tuple(p*flip)) for p in source])*flip
    affine_errors=np.linalg.norm(source_native-truth_native,axis=1)
    manifest=dict(coordinate_system='RAS_mm',selection_rule='sub-0010 development; sub-0086 and sub-0101 chosen as next two sorted available IDs before outcomes',preprocessing=cfg.alignment,config=OmegaConf.to_container(cfg,resolve=True),optimizer_stages=stages,annotation_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source_ann,target_ann]},pairs=[dict(id=cfg.subject_id,source_image=str(fixed_path),target_image=str(out/'aligned.nii.gz'),landmark_ids=ids,source_landmarks_ras_mm=source.tolist(),target_landmarks_ras_mm=truth.tolist())])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'geometry.json').write_text(json.dumps(dict(native_truth=truth_native.tolist(),affine_only_native_errors_mm=affine_errors.tolist(),affine_only_native_mean_mm=float(affine_errors.mean()),transform_matrix=list(transform.GetMatrix()),preparation_seconds=time.perf_counter()-started,roundtrip_passed=True,all32_in_grid=True),indent=2))
    print(json.dumps({'subject':cfg.subject_id,'alignment':cfg.alignment,'affine_only_native_mean':float(affine_errors.mean())}),flush=True)


if __name__ == '__main__':
    main()
