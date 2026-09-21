# source: FreeSurfer mri_synthmorph in freesurfer/synthmorph:4.
# OCI digest: sha256:4438987d847dcefd22bf274af4aa4db3f19bab22dc8641c928362cf229de6ff0
# The container owns all inference and preprocessing; no upstream math is reimplemented.
from os import environ
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import torch

from data.registration_transforms import compose_voxel_displacement_with_header_affines
from eval.registration.solvers.interface import RegistrationSolver


def ras_displacement_to_voxels(ras, fixed_affine, moving_affine):
    """convert upstream physical RAS offsets to fixed-to-moving XYZ voxel offsets."""
    assert ras.ndim == 4 and ras.shape[-1] == 3
    offsets = torch.from_numpy(np.ascontiguousarray(ras)).permute(3, 0, 1, 2).double()
    fixed_offsets = torch.einsum(
        'ij,jxyz->ixyz', torch.linalg.inv(fixed_affine.cpu().double()[:3, :3]), offsets,
    )
    return compose_voxel_displacement_with_header_affines(
        fixed_offsets, fixed_affine.cpu(), moving_affine.cpu(),
    ).contiguous().float()


class SynthMorphSolver(RegistrationSolver):
    """run pinned upstream SynthMorph in a container with native NIfTI geometry."""

    name = 'synthmorph'
    standalone = True

    def __init__(self, registration_cfg, device):
        assert registration_cfg.metric is None, 'standalone SynthMorph requires metric=null'
        assert not registration_cfg.dataset.synthesize_moving_image, 'SynthMorph reads native files; synthetic moving images are unsupported'
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)
        cfg = registration_cfg.solver
        assert cfg.model == 'deform', 'this adapter uses deformable-only registration'
        assert not cfg.use_masks, 'SynthMorph uses native images without registration masks'
        assert 0 < cfg.regularization < 1
        assert cfg.integration_steps >= 5
        assert cfg.extent in (192, 256)
        assert cfg.threads > 0
        assert self.device.type in ('cpu', 'cuda')
        self.image_path = Path(cfg.container_image).resolve()
        assert self.image_path.is_file(), f'SynthMorph container missing: {self.image_path}'

    def register(self, metric, sample, sample_dir):
        assert metric is None, 'standalone SynthMorph does not accept an external metric'
        cfg = self.registration_cfg.solver
        with TemporaryDirectory(prefix='sigmi-synthmorph-') as temporary:
            work = Path(temporary)
            command = [str(cfg.container_runtime), 'exec', '--cleanenv', '--no-home',
                       '--bind', f'{work}:/work', '--pwd', '/work']
            for role in ('moving', 'fixed'):
                path = Path(sample[f'{role}_path']).resolve()
                assert path.is_file(), f'SynthMorph input missing: {path}'
                command.extend(['--bind', f'{path.parent}:/{role}_input:ro'])
            if self.device.type == 'cuda':
                index = 0 if self.device.index is None else self.device.index
                visible = environ['CUDA_VISIBLE_DEVICES'].split(',')[index] if 'CUDA_VISIBLE_DEVICES' in environ else str(index)
                command.extend(['--nv', '--env', f'CUDA_VISIBLE_DEVICES={visible}'])
            command.extend([
                str(self.image_path), 'mri_synthmorph', 'register',
                '-m', str(cfg.model), '-r', str(cfg.regularization),
                '-n', str(cfg.integration_steps), '-e', str(cfg.extent),
                '-j', str(cfg.threads), '-t', 'warp.nii.gz', '-o', 'warped.nii.gz',
            ])
            if self.device.type == 'cuda':
                command.append('-g')
            command.extend([f'/{role}_input/{Path(sample[f"{role}_path"]).resolve().name}'
                            for role in ('moving', 'fixed')])
            completed = run(command, check=False, capture_output=True, text=True)
            if sample_dir is not None:
                Path(sample_dir).mkdir(parents=True, exist_ok=True)
                (Path(sample_dir) / 'synthmorph.log').write_text(completed.stdout + completed.stderr)
            if completed.returncode != 0:
                print(completed.stdout + completed.stderr, file=sys.stderr, flush=True)
            completed.check_returncode()
            warp = nib.load(work / 'warp.nii.gz')
            assert warp.shape == (*sample['fixed'].shape[2:], 3)
            np.testing.assert_allclose(warp.affine, sample['fixed_nifti_affine'].cpu().numpy(), atol=1e-4)
            displacement = ras_displacement_to_voxels(
                warp.get_fdata(dtype=np.float32), sample['fixed_nifti_affine'], sample['moving_nifti_affine'],
            )
            warped = torch.from_numpy(nib.load(work / 'warped.nii.gz').get_fdata(dtype=np.float32).copy())[None, None]
        assert torch.isfinite(displacement).all() and torch.isfinite(warped).all()
        history = [{'step': 1, 'stage': 'synthmorph', 'stage_step': 1, 'loss': None}]
        debug = [] if sample_dir is None else [{'step': 1, 'warped_moving': warped, 'displacement': displacement}]
        return {'affine': sample['initial_affine'].clone(), 'displacement': displacement,
                'warped_moving': warped, 'history': history, 'debug_warped': debug}
