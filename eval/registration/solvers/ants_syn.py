from pathlib import Path
from tempfile import TemporaryDirectory

import ants
from ants.internal import get_lib_fn, get_pointer_string, process_arguments
import torch
import torch.nn.functional as F

from data.registration_transforms import (
    compose_voxel_displacement_with_header_affines,
)
from eval.registration.mapping_utils import (
    identity_mapping_filter,
    mapping_from_values,
    mapping_values_and_mask,
    registration_sample_mapping,
)
from eval.registration.solvers.interface import RegistrationSolver


def _ants_channels(reference, values):
    """copy one project xyz feature tensor into scalar ANTs images."""
    assert values.ndim == 5 and values.shape[0] == 1
    assert tuple(reference.shape) == tuple(values.shape[2:])
    return [
        reference.new_image_like(values[0, channel].float().cpu().numpy())
        for channel in range(values.shape[1])
    ]


def _ants_mask(reference, mask):
    """copy one project xyz validity mask into the ANTs reference geometry."""
    assert mask.ndim == 5 and tuple(mask.shape) == (1, 1, *reference.shape)
    mask_image = reference.new_image_like(
        mask[0, 0].float().cpu().numpy()
    )
    return mask_image != 0


def _metric_arguments(solver_cfg, fixed_images, moving_images):
    """build the paper's literal one- or multi-metric ANTs arguments."""
    assert len(fixed_images) == len(moving_images)
    if str(solver_cfg.metric.name) == "mi":
        assert len(fixed_images) == 1
        return [
            (
                f"MI[{get_pointer_string(fixed_images[0])},"
                f"{get_pointer_string(moving_images[0])},"
                f"{float(solver_cfg.metric.weight)},"
                f"{int(solver_cfg.metric.parameter)},"
                f"{solver_cfg.metric.sampling_strategy},"
                f"{float(solver_cfg.metric.sampling_fraction)}]"
            )
        ]
    assert str(solver_cfg.metric.name) == "mean_squares"
    return [
        (
            f"MeanSquares[{get_pointer_string(fixed_image)},"
            f"{get_pointer_string(moving_image)},"
            f"{float(solver_cfg.metric.weight)},"
            f"{int(solver_cfg.metric.parameter)},"
            f"{solver_cfg.metric.sampling_strategy},"
            f"{float(solver_cfg.metric.sampling_fraction)}]"
        )
        for fixed_image, moving_image in zip(fixed_images, moving_images)
    ]


def _run_ants_registration(
    solver_cfg,
    fixed_images,
    moving_images,
    fixed_mask,
    moving_mask,
    output_prefix,
    warped_path,
):
    """call the compiled ANTs registration entrypoint without a subprocess."""
    metric_args = _metric_arguments(
        solver_cfg,
        fixed_images=fixed_images,
        moving_images=moving_images,
    )
    args = [
        "--verbose",
        str(int(bool(solver_cfg.verbose))),
        "--dimensionality",
        "3",
        "--float",
        "1",
        "--output",
        f"[{output_prefix},{warped_path}]",
        "--transform",
        f"SyN[{float(solver_cfg.gradient_step)}]",
    ]
    for metric_arg in metric_args:
        args.extend(["--metric", metric_arg])
    args.extend(
        [
            "--convergence",
            "x".join(str(int(value)) for value in solver_cfg.iterations),
            "--shrink-factors",
            "x".join(str(int(value)) for value in solver_cfg.shrink_factors),
            "--smoothing-sigmas",
            (
                "x".join(
                    str(int(value)) for value in solver_cfg.smoothing_sigmas
                )
                + str(solver_cfg.smoothing_units)
            ),
            "--interpolation",
            str(solver_cfg.interpolation),
            "--masks",
            (
                f"[{get_pointer_string(fixed_mask)},"
                f"{get_pointer_string(moving_mask)}]"
            ),
        ]
    )
    exit_code = get_lib_fn("antsRegistration")(process_arguments(args))
    assert exit_code == 0, f"ANTs registration failed with exit code {exit_code}"


def _evaluator_displacement_from_ants_warp(
    warp_path,
    fixed_nifti_affine,
    moving_nifti_affine,
):
    """convert an ANTs LPS physical warp to fixed-to-moving xyz voxel offsets."""
    warp_lps = torch.from_numpy(ants.image_read(str(warp_path)).numpy()).float()
    assert warp_lps.ndim == 4 and warp_lps.shape[-1] == 3
    fixed_shape = tuple(int(value) for value in warp_lps.shape[:3])
    axes = [torch.arange(size, dtype=torch.float64) for size in fixed_shape]
    fixed_voxels = torch.stack(
        torch.meshgrid(*axes, indexing="ij"),
        dim=-1,
    )
    ones = torch.ones((*fixed_shape, 1), dtype=torch.float64)
    fixed_homogeneous = torch.cat([fixed_voxels, ones], dim=-1)
    fixed_world_ras = torch.einsum(
        "ij,xyzj->xyzi",
        fixed_nifti_affine.double(),
        fixed_homogeneous,
    )
    lps_to_ras = warp_lps.new_tensor([-1.0, -1.0, 1.0]).double()
    moving_world_ras = fixed_world_ras[..., :3] + warp_lps.double() * lps_to_ras
    moving_world_homogeneous = torch.cat(
        [moving_world_ras, ones],
        dim=-1,
    )
    moving_voxels = torch.einsum(
        "ij,xyzj->xyzi",
        torch.linalg.inv(moving_nifti_affine.double()),
        moving_world_homogeneous,
    )[..., :3]
    return (
        moving_voxels - fixed_voxels
    ).permute(3, 0, 1, 2).contiguous().float()


def _warp_values(values, displacement):
    """sample one xyz tensor with fixed-to-moving voxel offsets."""
    assert values.ndim == 5 and values.shape[0] == 1
    assert displacement.ndim == 4 and displacement.shape[0] == 3
    spatial_shape = tuple(int(value) for value in displacement.shape[1:])
    identity = F.affine_grid(
        torch.eye(3, 4, dtype=torch.float32).unsqueeze(0),
        (1, 1, *spatial_shape),
        align_corners=True,
    )
    scale = values.new_tensor(
        [(value - 1) / 2 for value in values.shape[2:]]
    ).view(1, 1, 1, 1, 3)
    normalized = (
        displacement.permute(1, 2, 3, 0).unsqueeze(0).to(values) / scale
    ).flip(-1)
    return F.grid_sample(
        values.float(),
        identity.to(values) + normalized.float(),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


def _warped_metric_mapping(fixed, moving, displacement, use_masks):
    """warp metric values and validity into the fixed mapping geometry."""
    fixed_values, fixed_mask = mapping_values_and_mask(fixed)
    moving_values, moving_mask = mapping_values_and_mask(moving)
    warped_values = _warp_values(moving_values, displacement)
    warped_mask = (
        _warp_values(moving_mask.float(), displacement) > 0.999
        if use_masks
        else torch.ones_like(fixed_mask)
    )
    assert tuple(warped_values.shape[2:]) == tuple(fixed_values.shape[2:])
    return mapping_from_values(
        warped_values,
        fixed,
        fixed_mask & warped_mask,
    )


class ANTsSyNSolver(RegistrationSolver):
    """reproduce anatomix paper's deformable-only ANTs SyN protocol."""

    name = "ants_syn"

    def __init__(self, registration_cfg, device):
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)

    def register(self, metric, sample, sample_dir):
        _ = sample_dir
        solver_cfg = self.registration_cfg.solver
        assert bool(self.registration_cfg.dataset.use_masks)
        assert sample["fixed_mask"] is not None
        assert sample["moving_mask"] is not None
        assert len(solver_cfg.iterations) == len(solver_cfg.shrink_factors)
        assert len(solver_cfg.iterations) == len(solver_cfg.smoothing_sigmas)
        assert len(metric.optimizers()) == 0, "ANTs SyN requires a frozen metric"

        fixed_mapping = registration_sample_mapping(
            sample=sample,
            role="fixed",
            device=self.device,
            use_masks=True,
        )
        moving_mapping = registration_sample_mapping(
            sample=sample,
            role="moving",
            device=self.device,
            use_masks=True,
        )
        fixed = metric.preprocess(
            fixed_mapping,
            role="fixed",
            mapping_filter=identity_mapping_filter,
        )
        moving = metric.preprocess(
            moving_mapping,
            role="moving",
            mapping_filter=identity_mapping_filter,
        )
        fixed_values, _ = mapping_values_and_mask(fixed)
        moving_values, _ = mapping_values_and_mask(moving)
        assert fixed_values.shape == moving_values.shape
        assert tuple(fixed_values.shape[2:]) == tuple(sample["fixed"].shape[2:])

        fixed_reference = ants.image_read(str(sample["fixed_path"]))
        moving_reference = ants.image_read(str(sample["moving_path"]))
        fixed_mask = _ants_mask(fixed_reference, sample["fixed_mask"])
        moving_mask = _ants_mask(moving_reference, sample["moving_mask"])
        if str(solver_cfg.metric.name) == "mi":
            fixed_images = [fixed_reference]
            moving_images = [moving_reference]
        else:
            fixed_images = _ants_channels(fixed_reference, fixed_values)
            moving_images = _ants_channels(moving_reference, moving_values)

        initial_displacement = compose_voxel_displacement_with_header_affines(
            torch.zeros(
                (3, *sample["fixed"].shape[2:]),
                dtype=torch.float32,
            ),
            sample["fixed_nifti_affine"],
            sample["moving_nifti_affine"],
        ).contiguous().cpu().float()
        metric.initialize_pair(fixed=fixed, moving=moving)
        metric.maybe_fit_for_fixed_deformation(fixed=fixed, moving=moving)
        metric.initialize_fixed_cache(fixed)
        initial_warped_metric = _warped_metric_mapping(
            fixed=fixed,
            moving=moving,
            displacement=initial_displacement.to(self.device),
            use_masks=True,
        )
        with torch.no_grad():
            initial_loss = metric.loss(fixed, initial_warped_metric, cache_key=0)

        with TemporaryDirectory(prefix="sigmi-ants-syn-") as temp_dir:
            temp_dir = Path(temp_dir)
            output_prefix = temp_dir / "moved_"
            warped_path = temp_dir / "warped_metric.nii.gz"
            _run_ants_registration(
                solver_cfg=solver_cfg,
                fixed_images=fixed_images,
                moving_images=moving_images,
                fixed_mask=fixed_mask,
                moving_mask=moving_mask,
                output_prefix=output_prefix,
                warped_path=warped_path,
            )
            warp_path = temp_dir / "moved_0Warp.nii.gz"
            assert warp_path.is_file(), f"ANTs warp not found: {warp_path}"
            final_displacement = _evaluator_displacement_from_ants_warp(
                warp_path=warp_path,
                fixed_nifti_affine=sample["fixed_nifti_affine"],
                moving_nifti_affine=sample["moving_nifti_affine"],
            )
            warped_output = ants.apply_transforms(
                fixed=fixed_reference,
                moving=moving_reference,
                transformlist=[str(warp_path)],
                interpolator="linear",
            )
            final_warped_output = torch.from_numpy(
                warped_output.numpy()
            )[None, None].float()

        final_warped_metric = _warped_metric_mapping(
            fixed=fixed,
            moving=moving,
            displacement=final_displacement.to(self.device),
            use_masks=True,
        )
        metric.initialize_fixed_cache(fixed)
        with torch.no_grad():
            final_loss = metric.loss(fixed, final_warped_metric, cache_key=0)

        initial_warped_output = _warp_values(
            sample["moving"].float(),
            initial_displacement,
        ).cpu()
        final_step = sum(int(value) for value in solver_cfg.iterations)
        history = [
            {
                "step": 0,
                "stage": "initial",
                "stage_step": 0,
                "loss": float(initial_loss.cpu()),
            },
            {
                "step": final_step,
                "stage": "syn",
                "stage_step": final_step,
                "loss": float(final_loss.cpu()),
            },
        ]
        debug_steps = {
            int(value) for value in self.registration_cfg.visualization.step_indices
        }
        debug_warped = []
        if 0 in debug_steps:
            debug_warped.append(
                {
                    "step": 0,
                    "warped_moving": initial_warped_output,
                    "displacement": initial_displacement,
                }
            )
        if final_step in debug_steps:
            debug_warped.append(
                {
                    "step": final_step,
                    "warped_moving": final_warped_output,
                    "displacement": final_displacement,
                }
            )
        return {
            "affine": sample["initial_affine"].clone(),
            "displacement": final_displacement,
            "warped_moving": final_warped_output,
            "history": history,
            "debug_warped": debug_warped,
        }
