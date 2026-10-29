import json
from pathlib import Path

from hydra import compose, initialize_config_dir
import nibabel as nib
import numpy as np
from omegaconf import OmegaConf
import torch

from eval.keypoint_match.core import matching_scores, voxel_to_world
from eval.keypoint_match.evaluator import encode, run_keypoint_match
from eval.metrics.sigmi import _load_checkpoint
from eval.metrics.utils import minmax_normalize_values


def main():
    """validate all loaders and exact matching on a noncubic identity pair."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    root = Path('outputs/keypoint_match_canary_20261020_retry1').resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    image = rng.normal(size=(37, 41, 43)).astype(np.float32)
    affine = np.array([[0., -2., 0., 30.], [1.5, 0., 0., -10.], [0., 0., 3., 8.], [0., 0., 0., 1.]])
    volume = nib.Nifti1Image(image, affine); volume.header.set_xyzt_units('mm')
    nib.save(volume, root / 'identity.nii.gz')
    xyz = np.array([[12., 15., 19.], [21., 24., 27.], [16., 20., 22.]])
    world = voxel_to_world(xyz, affine).tolist()
    manifest = dict(coordinate_system='RAS_mm', selection_rule='synthetic seeded identity correctness test; not a scientific result', pairs=[dict(id='identity', source_image=str(root/'identity.nii.gz'),target_image=str(root/'identity.nii.gz'),landmark_ids=['1','2','3'],source_landmarks_ras_mm=world,target_landmarks_ras_mm=world)])
    path = root / 'input.json'; path.write_text(json.dumps(manifest))
    OmegaConf.register_new_resolver('oc.eval', eval, replace=True)
    with initialize_config_dir(version_base='1.3', config_dir=str(Path('config').resolve())):
        cfg = compose(config_name='keypoint_match').eval.keypoint_match
    cfg.manifest = str(path); cfg.case_ids = ['identity']
    for method in ['mind_ssc', 'anatomix', 'sigmi']:
        cfg.method = method
        result = run_keypoint_match(cfg, root / method)
        assert result['tre_mean_mm'] == 0, result
        print(json.dumps(result), flush=True)
    model = _load_checkpoint(cfg.sigmi).cuda().eval()
    with torch.inference_mode():
        tensor = torch.from_numpy(image)[None,None]
        tiled = encode(tensor, cfg, model)
        dense = model.encode(minmax_normalize_values(tensor).cuda(), stride=1, pad=True).cpu()
        torch.testing.assert_close(tiled, dense, rtol=2e-5, atol=2e-5)
        a=torch.ones(1,model.embedding_dim,device='cuda')
        scores=matching_scores(a,torch.cat([a,-a]),'sigmi',model)
        center=model.pmi(model.siglip_bias)
        torch.testing.assert_close(scores[0],torch.stack([center+model.siglip_temp,center-model.siglip_temp]),rtol=1e-5,atol=1e-5)
    (root/'passed.json').write_text(json.dumps({'identity_all_methods':True,'tiled_dense_parity':True,'pmi_theoretical_bounds':True}))


if __name__ == '__main__':
    main()
