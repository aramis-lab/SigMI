import csv
import hashlib
import itertools
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from monai.inferers import sliding_window_inference
import nibabel as nib
import numpy as np
from omegaconf import OmegaConf
import torch
import SimpleITK as sitk
import torch.nn.functional as F

from eval.keypoint_match.patches import visualize_patches
from eval.keypoint_match.feature_audit import audit_features
from eval.keypoint_match.core import ranked_topk, oracle_topk, matching_scores, sample_features, summarize, voxel_to_world, world_to_voxel
from eval.metrics.anatomix import AnatomixMetric
from eval.metrics.sigmi import _load_checkpoint
from eval.metrics.utils import minmax_normalize_values
from eval.registration.convex_adam_upstream.convex_adam_utils import MINDSSC


def digest(path):
    """record immutable input identities alongside the resolved configuration."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encode(image, cfg, model):
    """extract xyz features using bounded gpu tiles and a cpu feature store."""
    device = cfg.device
    if cfg.method == 'mind_ssc':
        return MINDSSC(image.to(device), radius=cfg.mind.radius, dilation=cfg.mind.dilation, device=device).cpu()
    image = minmax_normalize_values(image)
    if cfg.method == 'anatomix':
        sw = cfg.anatomix.sliding_window
        return sliding_window_inference(image, roi_size=list(sw.roi_size), sw_batch_size=sw.batch_size, predictor=model.model, overlap=sw.overlap, mode=sw.mode, sigma_scale=sw.sigma_scale, sw_device=device, device='cpu')
    radius = model.receptive_field // 2
    shape = image.shape[2:]
    padded = F.pad(image, (radius,) * 6, mode='constant', value=0)
    result = torch.empty((1, model.embedding_dim, *shape), dtype=torch.float32)
    for start in itertools.product(*(range(0, s, cfg.tile_size) for s in shape)):
        end = tuple(min(s + cfg.tile_size, n) for s, n in zip(start, shape))
        slices = tuple(slice(s, e) for s, e in zip(start, end))
        support = tuple(slice(s, e + 2 * radius) for s, e in zip(start, end))
        features = model.encode(padded[(slice(None), slice(None), *support)].to(device), stride=1, pad=False)
        result[(slice(None), slice(None), *slices)] = features.cpu()
    return result


def visualize(source, target, query, truth, prediction, score_map, limits, error, path, cfg):
    """show query and three target planes with physical error and fixed pmi limits."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 5))
    z = int(round(query[2]))
    axes[0].imshow(source[:, :, z].T, cmap='gray', origin='lower')
    axes[0].plot(query[0], query[1], 'c+', ms=12, label='source query')
    axes[0].legend(); axes[0].set_title(f'source z={z}')
    for axis in range(3):
        plane = int(round(truth[axis])); dims = [i for i in range(3) if i != axis]
        ax = axes[axis + 1]
        ax.imshow(np.take(target, plane, axis=axis).T, cmap='gray', origin='lower')
        if cfg.method == 'sigmi':
            im = ax.imshow(np.take(score_map, plane, axis=axis).T, cmap='RdYlGn', norm=SymLogNorm(linthresh=cfg.visualization.linthresh, vmin=limits[0], vmax=limits[1]), alpha=0.65, origin='lower')
        ax.plot(truth[dims[0]], truth[dims[1]], 'co', mfc='none', ms=10, label='ground truth')
        ax.plot(prediction[dims[0]], prediction[dims[1]], 'mx', ms=10, label='prediction (projected)')
        ax.set_title(f'axis {axis}={plane}; pred={prediction[axis]:.0f}'); ax.legend(fontsize=7)
    if cfg.method == 'sigmi':
        fig.colorbar(im, ax=axes[1:].tolist(), label='PMI; theoretical checkpoint range', shrink=0.65)
    fig.suptitle(f'{cfg.method} | TRE {error:.3f} mm | target planes through ground truth')
    fig.savefig(path, dpi=140, bbox_inches='tight'); plt.close(fig)


@torch.inference_mode()
def run_keypoint_match(cfg, output_dir):
    output_dir = Path(output_dir) / 'keypoint_match'
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path(cfg.manifest).read_text())
    assert manifest['coordinate_system'] == 'RAS_mm'
    assert manifest['selection_rule']
    pairs = [p for p in manifest['pairs'] if p['id'] in list(cfg.case_ids)]
    assert [p['id'] for p in pairs] == list(cfg.case_ids)
    model = None
    limits = None
    if cfg.method == 'sigmi':
        model = _load_checkpoint(cfg.sigmi).to(cfg.device).eval()
        shift = float(model.pmi(model.siglip_bias).item()); temperature = float(model.siglip_temp.item())
        limits = [shift - temperature, shift + temperature]
    elif cfg.method == 'anatomix':
        model = AnatomixMetric(cfg.anatomix)
        model.model.to(cfg.device)
    else:
        assert cfg.method == 'mind_ssc'
    provenance = {'manifest': manifest, 'manifest_sha256': digest(cfg.manifest), 'config': OmegaConf.to_container(cfg, resolve=True), 'pmi_limits': limits, 'files': {}, 'torch': torch.__version__, 'code_sha256': {str(p): digest(p) for p in [Path(__file__), Path(__file__).with_name('core.py')]}}
    if cfg.method == 'sigmi':
        for p in [*Path(cfg.sigmi.checkpoint_dir).glob(cfg.sigmi.checkpoint_glob), Path(cfg.sigmi.config_path), Path(cfg.sigmi.snapshot_dir) / 'discriminator/fully_convolutional.py']:
            provenance['files'][str(p)] = digest(p)
    elif cfg.method == 'anatomix':
        provenance['files'][cfg.anatomix.checkpoint_path] = digest(cfg.anatomix.checkpoint_path)
    rows, case_rows = [], []
    ranked_rows = []
    transform = None if cfg.native_transform is None else sitk.ReadTransform(cfg.native_transform)
    if transform is not None:
        provenance["files"][cfg.native_transform] = digest(cfg.native_transform)
    for pair in pairs:
        start = time.perf_counter()
        source_nii, target_nii = nib.load(pair['source_image']), nib.load(pair['target_image'])
        assert source_nii.header.get_xyzt_units()[0] == target_nii.header.get_xyzt_units()[0] == 'mm'
        source, target = source_nii.get_fdata(dtype=np.float32), target_nii.get_fdata(dtype=np.float32)
        assert source.ndim == target.ndim == 3
        assert np.isfinite(source).all() and np.isfinite(target).all()
        for name in ('source_image', 'target_image'):
            provenance['files'][pair[name]] = digest(pair[name])
        candidate_mask = None
        if cfg.candidate_mask is not None:
            mask_nii = nib.load(cfg.candidate_mask)
            np.testing.assert_allclose(mask_nii.affine, target_nii.affine, atol=1e-6)
            candidate_mask = mask_nii.get_fdata() > 0
            assert candidate_mask.shape == target.shape and candidate_mask.sum() >= max(cfg.topk)
            provenance['files'][cfg.candidate_mask] = digest(cfg.candidate_mask)
        source_world = np.asarray(pair['source_landmarks_ras_mm'], dtype=np.float64)
        truth_world = np.asarray(pair['target_landmarks_ras_mm'], dtype=np.float64)
        assert source_world.shape == truth_world.shape == (len(pair['landmark_ids']), 3)
        query_xyz = world_to_voxel(source_world, source_nii.affine)
        truth_xyz = world_to_voxel(truth_world, target_nii.affine)
        assert np.all((truth_xyz >= 0) & (truth_xyz <= np.array(target.shape) - 1))
        sf = encode(torch.from_numpy(source)[None, None], cfg, model)
        if cfg.audit_features:
            assert cfg.method == 'sigmi'
            audit = audit_features(torch.from_numpy(source)[None,None], sf, query_xyz, model, cfg.device)
            (output_dir / 'feature_audit.json').write_text(json.dumps(audit, indent=2))
        query = sample_features(sf, torch.tensor(query_xyz, dtype=torch.float32)).to(cfg.device)
        del sf
        tf = encode(torch.from_numpy(target)[None, None], cfg, model).flatten(2)[0].T
        best = torch.empty((len(query), 0), device=cfg.device)
        best_index = torch.empty((len(query), 0), dtype=torch.int64, device=cfg.device)
        maps = np.empty((min(cfg.visualization.max_landmarks, len(query)), len(tf)), dtype=np.float32)
        for offset in range(0, len(tf), cfg.candidate_chunk_size):
            scores = matching_scores(query, tf[offset:offset + cfg.candidate_chunk_size].to(cfg.device), cfg.method, model)
            if candidate_mask is not None:
                eligible = torch.from_numpy(candidate_mask.reshape(-1)[offset:offset + scores.shape[1]]).to(cfg.device)
                scores[:, ~eligible] = -torch.inf
            indices = torch.arange(offset, offset + scores.shape[1], device=cfg.device)[None].expand(len(query), -1)
            values, indices = ranked_topk(scores, indices, max(cfg.topk))
            best, best_index = ranked_topk(torch.cat((best, values), 1), torch.cat((best_index, indices), 1), max(cfg.topk))
            maps[:, offset:offset + scores.shape[1]] = scores[:len(maps)].cpu().numpy()
        assert bool(torch.isfinite(best).all())
        provenance['candidate_count'] = int(np.prod(target.shape) if candidate_mask is None else candidate_mask.sum())
        provenance['gt_in_candidate_mask'] = None if candidate_mask is None else [bool(candidate_mask[tuple(p)]) for p in np.rint(truth_xyz).astype(int)]
        ranked_xyz = np.stack(np.unravel_index(best_index.cpu().numpy(), target.shape), axis=-1)
        ranked_world = voxel_to_world(ranked_xyz, target_nii.affine)
        ranked_errors = np.linalg.norm(ranked_world - truth_world[:, None], axis=-1)
        frames = {cfg.distance_frame: ranked_errors}
        if transform is not None:
            flip = np.array([-1., -1., 1.])
            native_pred = np.array([transform.TransformPoint(tuple(p * flip)) for p in ranked_world.reshape(-1, 3)]).reshape(ranked_world.shape) * flip
            native_truth = np.array([transform.TransformPoint(tuple(p * flip)) for p in truth_world]) * flip
            frames['native_mm'] = np.linalg.norm(native_pred - native_truth[:, None], axis=-1)
        prediction = ranked_xyz[:, 0]

        prediction_world = voxel_to_world(prediction, target_nii.affine)
        errors = np.linalg.norm(prediction_world - truth_world, axis=1)
        for index, landmark in enumerate(pair['landmark_ids']):
            rows.append(dict(case_id=pair['id'], landmark_id=landmark, tre_mm=float(errors[index]), query_ras_mm=source_world[index].tolist(), prediction_ras_mm=prediction_world[index].tolist(), truth_ras_mm=truth_world[index].tolist(), prediction_voxel_xyz=prediction[index].tolist(), score=float(best[index, 0])))
            ranked_rows.append(dict(case_id=pair['id'], landmark_id=landmark, voxel_xyz=ranked_xyz[index].tolist(), score=best[index].cpu().tolist(), errors_by_frame={name: value[index].tolist() for name, value in frames.items()}))
            visualize_patches(source, target, query_xyz[index], truth_xyz[index], ranked_xyz[index], best[index].cpu().numpy(), {name: value[index] for name, value in frames.items()}, output_dir / f'{pair["id"]}_{landmark}_patches.png', cfg, pair['id'], landmark)
            if index < len(maps):
                visualize(source, target, query_xyz[index], truth_xyz[index], prediction[index], maps[index].reshape(target.shape), limits, errors[index], output_dir / f'{pair["id"]}_{landmark}.png', cfg)
        case_rows.append(dict(case_id=pair['id'], elapsed_seconds=time.perf_counter()-start, topk={name: oracle_topk(value, cfg.topk, cfg.sdr_thresholds_mm) for name, value in frames.items()}, **summarize(errors, cfg.sdr_thresholds_mm)))
        del tf
        (output_dir / 'landmarks.json').write_text(json.dumps(rows, indent=2))
    (output_dir / 'ranked_voxels.json').write_text(json.dumps(ranked_rows, indent=2))
    summary = dict(method=cfg.method, aggregation='pooled landmarks; population standard deviation', per_case=case_rows, **summarize([r['tre_mm'] for r in rows], cfg.sdr_thresholds_mm))
    for name, value in [('results', summary), ('manifest', provenance)]:
        (output_dir / f'{name}.json').write_text(json.dumps(value, indent=2))
    for name, values in [('landmarks', rows), ('sample_metrics', case_rows)]:
        with (output_dir / f'{name}.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    return summary
