# source: uncbiag/uniGradICON src/unigradicon/__init__.py
# revision: 3e83a9268b09308660c4857c7956f895c1b4b7c3; byte-identical core in ../multigradicon_upstream/.
"""adapt pretrained MultiGradICON and its instance optimization to our evaluator."""

from pathlib import Path

import icon_registration.config as icon_config
from icon_registration.itk_wrapper import register_pair, register_pair_with_mask
from icon_registration.losses import LNCC, SquaredLNCC, MINDSSC
import itk
import numpy as np
import torch

from data.registration_transforms import compose_voxel_displacement_with_header_affines
from eval.registration.multigradicon_upstream import apply_mask, make_network, preprocess
from eval.registration.multigradicon_masking import enable_overlap_masking
from eval.registration.solvers.interface import RegistrationSolver


def _preprocess(image, modality, ultrasound_quantile, segmentation=None):
    """normalize sparse ultrasound using nonzero support, keeping padding zero."""
    if modality != "us":
        return preprocess(image, modality, segmentation)
    values = torch.from_numpy(itk.array_from_image(image))
    assert torch.isfinite(values).all() and (values >= 0).all()
    support = values[values > 0]
    assert support.numel() > 0
    assert 0 < ultrasound_quantile <= 1
    upper = torch.quantile(support, ultrasound_quantile).item()
    image = itk.clamp_image_filter(image, Bounds=(0., upper))
    image = itk.shift_scale_image_filter(image, shift=0., scale=1 / upper)
    return image if segmentation is None else apply_mask(image, segmentation)


def _similarity(cfg):
    """build the upstream instance-optimization similarity from Hydra."""
    if cfg.name == "lncc":
        return LNCC(sigma=cfg.sigma)
    if cfg.name == "lncc2":
        return SquaredLNCC(sigma=cfg.sigma)
    assert cfg.name == "mind"
    return MINDSSC(radius=cfg.radius, dilation=cfg.dilation)


def _itk_image(values, nifti_affine):
    """convert project XYZ tensors and RAS headers to ITK's ZYX/LPS boundary."""
    assert values.ndim == 5 and values.shape[:2] == (1, 1)
    image = itk.image_from_array(values[0, 0].detach().cpu().float().permute(2, 1, 0).contiguous().numpy())
    ras_to_lps = torch.diag(torch.tensor([-1., -1., 1., 1.], dtype=torch.float64))
    affine = ras_to_lps @ nifti_affine.cpu().double()
    spacing = torch.linalg.vector_norm(affine[:3, :3], dim=0)
    image.SetSpacing(spacing.tolist())
    image.SetOrigin(affine[:3, 3].tolist())
    image.SetDirection(itk.matrix_from_array((affine[:3, :3] / spacing).numpy().copy()))
    return image


def _evaluator_displacement(transform, fixed_image, fixed_affine, moving_affine):
    """sample an ITK physical transform as fixed-to-moving XYZ voxel offsets."""
    field = itk.transform_to_displacement_field_filter(
        transform, reference_image=fixed_image, use_reference_image=True,
    )
    lps = torch.from_numpy(itk.array_from_image(field)).permute(3, 2, 1, 0).double()
    ras = lps * lps.new_tensor([-1., -1., 1.])[:, None, None, None]
    fixed_voxel_offsets = torch.einsum(
        "ij,jxyz->ixyz", torch.linalg.inv(fixed_affine.double()[:3, :3]), ras,
    )
    displacement = compose_voxel_displacement_with_header_affines(
        fixed_voxel_offsets, fixed_affine, moving_affine,
    )
    return displacement.contiguous().float()


class MultiGradICONSolver(RegistrationSolver):
    """run the pretrained network and optional upstream per-pair refinement."""

    name = "multigradicon"
    standalone = True

    def __init__(self, registration_cfg, device):
        assert registration_cfg.metric is None, "standalone MultiGradICON requires metric=null"
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)
        cfg = registration_cfg.solver
        assert cfg.io_iterations is None or cfg.io_iterations > 0, "disable IO with null, not 0"
        assert cfg.io_learning_rate > 0
        assert not cfg.loss_function_masking or cfg.use_masks
        if cfg.intensity_conservation_loss:
            assert cfg.fixed_modality == cfg.moving_modality == "ct"
        checkpoint = Path(cfg.checkpoint_path)
        assert checkpoint.is_file(), f"MultiGradICON checkpoint not found: {checkpoint}"
        icon_config.device = self.device
        self.network = make_network(
            input_shape=list(cfg.input_shape),
            include_last_step=cfg.include_last_step,
            lmbda=cfg.inverse_consistency_weight,
            loss_fn=_similarity(cfg.similarity),
            use_label=False,
            apply_intensity_conservation_loss=cfg.intensity_conservation_loss,
        )
        if cfg.loss_function_masking:
            enable_overlap_masking(self.network)
        self.network.regis_net.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True,
        )
        self.network.to(self.device)
        self.network.eval()

    def register(self, metric, sample, sample_dir):
        assert metric is None, "standalone MultiGradICON does not accept an external metric"
        cfg = self.registration_cfg.solver
        icon_config.device = self.device
        fixed = _itk_image(sample["fixed"], sample["fixed_nifti_affine"])
        moving = _itk_image(sample["moving"], sample["moving_nifti_affine"])
        fixed_mask = moving_mask = None
        if cfg.use_masks:
            assert sample["fixed_mask"] is not None
            assert sample["moving_mask"] is not None
            fixed_mask = _itk_image(sample["fixed_mask"], sample["fixed_nifti_affine"])
            moving_mask = _itk_image(sample["moving_mask"], sample["moving_nifti_affine"])
        if cfg.loss_function_masking:
            transform, _, loss = register_pair_with_mask(
                self.network,
                _preprocess(moving, cfg.moving_modality, cfg.ultrasound_quantile),
                _preprocess(fixed, cfg.fixed_modality, cfg.ultrasound_quantile),
                mask_A=moving_mask,
                mask_B=fixed_mask,
                finetune_steps=cfg.io_iterations,
                learning_rate=cfg.io_learning_rate,
                return_artifacts=True,
            )
        else:
            transform, _, loss = register_pair(
                self.network,
                _preprocess(moving, cfg.moving_modality, cfg.ultrasound_quantile, moving_mask),
                _preprocess(fixed, cfg.fixed_modality, cfg.ultrasound_quantile, fixed_mask),
                finetune_steps=cfg.io_iterations,
                learning_rate=cfg.io_learning_rate,
                return_artifacts=True,
            )
        displacement = _evaluator_displacement(
            transform, fixed, sample["fixed_nifti_affine"], sample["moving_nifti_affine"],
        )
        warped = itk.resample_image_filter(
            moving, transform=transform,
            interpolator=itk.LinearInterpolateImageFunction.New(moving),
            use_reference_image=True, reference_image=fixed,
        )
        warped_values = torch.from_numpy(np.array(warped)).permute(2, 1, 0)[None, None].contiguous().float()
        final_step = 0 if cfg.io_iterations is None else cfg.io_iterations
        history = [{
            "step": final_step, "stage": "multigradicon", "stage_step": final_step,
            "loss": float(loss.all_loss),
            "similarity_loss": float(loss.similarity_loss),
            "inverse_consistency_loss": float(loss.inverse_consistency_loss),
        }]
        debug_warped = []
        if sample_dir is not None:
            debug_warped.append({
                "step": final_step, "warped_moving": warped_values,
                "displacement": displacement,
            })
        self.network.clean()
        return {
            "affine": sample["initial_affine"].clone(),
            "displacement": displacement,
            "warped_moving": warped_values,
            "history": history,
            "debug_warped": debug_warped,
        }
