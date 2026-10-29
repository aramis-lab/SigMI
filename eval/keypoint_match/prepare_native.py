import hashlib
import json
from pathlib import Path

import hydra
import nibabel as nib
import numpy as np
from omegaconf import OmegaConf

from eval.keypoint_match.core import world_to_voxel
from eval.keypoint_match.prepare_afids import read_afids


@hydra.main(version_base='1.3', config_path='../../config', config_name='keypoint_match_native_prepare')
def main(cfg):
    """keep native anatomy and physical landmarks; only permute/flip storage axes to ras."""
    root = Path(cfg.source_dir)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    native_path = root / f'{cfg.subject_id}_T1w.nii.gz'
    native = nib.load(native_path)
    canonical = nib.as_closest_canonical(native)
    assert nib.aff2axcodes(canonical.affine) == ('R', 'A', 'S')
    assert np.allclose(canonical.header.get_zooms(), (1, 1, 1))
    assert np.allclose(canonical.affine[:3, :3], np.eye(3))
    target_path = output / f'{cfg.subject_id}_native_ras.nii.gz'
    nib.save(canonical, target_path)
    source_path = root / 'mni2009c_T1w.nii.gz'
    source = nib.load(source_path)
    source_ann = root / 'mni2009c/tpl-MNI152NLin2009cAsym_res-01_desc-groundtruth_afids.fcsv'
    target_ann = root / 'afids-oasis/derivatives/afids_groundtruth' / cfg.subject_id / 'anat' / f'{cfg.subject_id}_space-T1w_desc-groundtruth_afids.fcsv'
    ids, query = read_afids(source_ann)
    target_ids, truth = read_afids(target_ann)
    assert ids == target_ids
    for points, image in ((query, source), (truth, native), (truth, canonical)):
        xyz = world_to_voxel(points, image.affine)
        assert np.all((xyz >= 0) & (xyz <= np.array(image.shape) - 1))
        np.testing.assert_allclose(nib.affines.apply_affine(image.affine, xyz), points, atol=1e-6)
    native_values = native.get_fdata(dtype=np.float32)
    canonical_values = canonical.get_fdata(dtype=np.float32)
    orientation = nib.orientations.ornt_transform(nib.orientations.io_orientation(native.affine), nib.orientations.axcodes2ornt(('R', 'A', 'S')))
    np.testing.assert_array_equal(nib.orientations.apply_orientation(native_values, orientation), canonical_values)
    manifest = dict(coordinate_system='RAS_mm', selection_rule='same preselected pilot subject sub-0010; all 32 released fiducials; no outcome selection', preprocessing='No anatomical registration. Header-defined axis permutation/flips to RAS only; native 1mm spacing and intensities preserved; no interpolation or estimated transform.', config=OmegaConf.to_container(cfg, resolve=True), native_geometry={'shape':list(native.shape),'affine':native.affine.tolist(),'axcodes':nib.aff2axcodes(native.affine)}, target_geometry={'shape':list(canonical.shape),'affine':canonical.affine.tolist(),'axcodes':nib.aff2axcodes(canonical.affine)}, annotation_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source_ann,target_ann)}, pairs=[dict(id=cfg.subject_id,source_image=str(source_path.resolve()),target_image=str(target_path.resolve()),landmark_ids=ids,source_landmarks_ras_mm=query.tolist(),target_landmarks_ras_mm=truth.tolist())])
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'native':manifest['native_geometry'],'target':manifest['target_geometry'],'landmarks':32,'voxel_values_exactly_preserved':True},indent=2))


if __name__ == '__main__':
    main()
