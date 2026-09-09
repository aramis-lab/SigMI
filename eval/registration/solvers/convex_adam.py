from math import lcm

from composable_mapping import LinearInterpolator
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data.registration_transforms import (
    compose_voxel_displacement_with_header_affines,
)
from eval.registration.artifact_utils import (
    maybe_create_metric_stage_visualization_dir,
)
from eval.registration.convex_adam_upstream.convex_adam_utils import (
    coupled_convex,
    inverse_consistency,
)
from eval.registration.mapping_utils import (
    cast_mapping,
    downsample_mapping,
    identity_mapping_filter,
    mapping_from_values,
    mapping_values,
    mapping_values_and_mask,
    registration_sample_mapping,
    resample_mapping,
)
from eval.registration.solvers.interface import RegistrationSolver


def _padding_to_multiple(spatial_shape, multiple):
    """split the minimum padding evenly across every spatial axis."""
    padding = []
    for size in spatial_shape:
        total = (-size) % multiple
        padding.append((total // 2, total - total // 2))
    return tuple(padding)


def _pad_spatial(tensor, padding):
    """zero-pad a five-dimensional tensor using spatial-axis padding pairs."""
    flat_padding = tuple(value for pair in reversed(padding) for value in pair)
    return F.pad(tensor, flat_padding, value=0)


def _crop_spatial(tensor, padding):
    """remove spatial padding while retaining batch and channel dimensions."""
    slices = [slice(None), slice(None)]
    for size, (before, after) in zip(tensor.shape[2:], padding):
        slices.append(slice(before, size - after if after > 0 else None))
    return tensor[tuple(slices)]


def _evaluator_displacement(
    displacement,
    padding,
    fixed_nifti_affine,
    moving_nifti_affine,
):
    """convert the solver field to original fixed-to-moving voxel offsets."""
    # Upstream's correlate() reorders its affine_grid candidate lattice so the
    # optimized field channels follow the input tensor's spatial axis order.
    # Project registration tensors are XYZ, so the field is already XYZ here.
    displacement_xyz = _crop_spatial(displacement, padding)[0]
    return compose_voxel_displacement_with_header_affines(
        displacement_xyz,
        fixed_nifti_affine,
        moving_nifti_affine,
    ).contiguous().cpu().float()


def _pad_registration_sample(sample, multiple):
    """zero-pad image pairs to the solver lattice and retain mask semantics."""
    spatial_shape = tuple(int(value) for value in sample["fixed"].shape[2:])
    assert tuple(sample["moving"].shape[2:]) == spatial_shape
    padding = _padding_to_multiple(spatial_shape, multiple)
    padded = dict(sample)
    for role in ("fixed", "moving"):
        padded[role] = _pad_spatial(sample[role], padding)
        nifti_affine = sample[f"{role}_nifti_affine"]
        padded_nifti_affine = nifti_affine.clone()
        padding_before = torch.tensor(
            [pair[0] for pair in padding],
            dtype=nifti_affine.dtype,
        )
        padded_nifti_affine[:3, 3] -= (
            nifti_affine[:3, :3] @ padding_before
        )
        padded[f"{role}_nifti_affine"] = padded_nifti_affine
        mask = sample[f"{role}_mask"]
        padded[f"{role}_mask"] = (
            None if mask is None else _pad_spatial(mask, padding)
        )
    return padded, padding


def _upstream_displacement_candidates(half_width, device, dtype):
    """reproduce the candidate-vector ordering used by upstream ConvexAdam."""
    coordinates = torch.arange(
        -half_width,
        half_width + 1,
        device=device,
        dtype=dtype,
    )
    z, y, x = torch.meshgrid(
        coordinates,
        coordinates,
        coordinates,
        indexing="ij",
    )
    return torch.stack((x, y, z)).reshape(3, -1, 1)


def _anatomix_coupled_convex(
    ssd,
    ssd_argmin,
    displacement_mesh,
    grid_spacing,
    shape,
):
    """reproduce anatomix's cumulative coupled-convex update."""
    sampled_shape = tuple(int(value) // grid_spacing for value in shape)
    displacement = F.avg_pool3d(
        displacement_mesh.view(3, -1)[:, ssd_argmin.reshape(-1)].reshape(
            1,
            3,
            *sampled_shape,
        ),
        kernel_size=3,
        padding=1,
        stride=1,
    )
    coefficients = torch.tensor([0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    for coefficient in coefficients:
        coupled_argmin = torch.zeros_like(ssd_argmin)
        with torch.no_grad():
            for index in range(sampled_shape[0]):
                coupled = ssd[:, index]
                coupled += coefficient * (
                    displacement_mesh
                    - displacement[:, :, index].reshape(3, 1, -1)
                ).square().sum(0).reshape(-1, sampled_shape[1], sampled_shape[2])
                coupled_argmin[index] = coupled.argmin(0)
        displacement = F.avg_pool3d(
            displacement_mesh.view(3, -1)[:, coupled_argmin.reshape(-1)].reshape(
                1,
                3,
                *sampled_shape,
            ),
            kernel_size=3,
            padding=1,
            stride=1,
        )
    return displacement


def _initial_displacement(metric, fixed, moving, solver_cfg, dtype):
    grid_sp = int(solver_cfg.grid_spacing)
    disp_hw = int(solver_cfg.displacement_half_width)
    fixed_values = mapping_values(fixed)
    spatial_shape = tuple(int(value) for value in fixed_values.shape[2:])
    for size in spatial_shape:
        assert size % grid_sp == 0, (
            "ConvexAdam spatial sizes must be divisible by grid_spacing: "
            f"shape={spatial_shape}, grid_spacing={grid_sp}"
        )

    fixed_stage = cast_mapping(fixed, dtype)
    moving_stage = cast_mapping(moving, dtype)
    displacement_candidates = _upstream_displacement_candidates(
        disp_hw,
        fixed_values.device,
        dtype,
    )
    cost_volume = _cost_volume(
        metric=metric,
        direction_index=0,
        fixed=fixed_stage,
        moving=moving_stage,
        displacement_mesh=displacement_candidates,
        sampling_spacing=grid_sp,
    )
    cost_volume = _mask_convex_cost_volume(
        cost_volume=cost_volume,
        fixed=fixed_stage,
        sampling_spacing=grid_sp,
    )
    cost_argmin = cost_volume.argmin(dim=0)
    coupled_convex_function = {
        "convex_adam": coupled_convex,
        "anatomix": _anatomix_coupled_convex,
    }[str(solver_cfg.coupled_convex_variant)]
    disp_soft = coupled_convex_function(
        cost_volume,
        cost_argmin,
        displacement_candidates,
        grid_sp,
        spatial_shape,
    )

    if bool(solver_cfg.inverse_consistency):
        reverse_cost_volume = _cost_volume(
            metric=metric,
            direction_index=1,
            fixed=moving_stage,
            moving=fixed_stage,
            displacement_mesh=displacement_candidates,
            sampling_spacing=grid_sp,
        )
        reverse_cost_volume = _mask_convex_cost_volume(
            cost_volume=reverse_cost_volume,
            fixed=moving_stage,
            sampling_spacing=grid_sp,
        )
        reverse_argmin = reverse_cost_volume.argmin(dim=0)
        reverse_soft = coupled_convex_function(
            reverse_cost_volume,
            reverse_argmin,
            displacement_candidates,
            grid_sp,
            spatial_shape,
        )
        scale = torch.tensor(
            [value // grid_sp - 1 for value in spatial_shape],
            device=fixed_values.device,
            dtype=dtype,
        ).view(1, 3, 1, 1, 1) / 2
        disp_consistent, _ = inverse_consistency(
            (disp_soft / scale).flip(1),
            (reverse_soft / scale).flip(1),
            iter=int(solver_cfg.inverse_consistency_iterations),
        )
        displacement = F.interpolate(
            disp_consistent.flip(1) * scale * grid_sp,
            size=spatial_shape,
            mode="trilinear",
            align_corners=False,
        )
    else:
        displacement = F.interpolate(
            disp_soft * grid_sp,
            size=spatial_shape,
            mode="trilinear",
            align_corners=False,
        )
    return displacement.float()


def _cost_volume(
    metric,
    direction_index,
    fixed,
    moving,
    displacement_mesh,
    sampling_spacing,
):
    """ask the metric to construct one regular candidate cost volume."""
    cost_volume = metric.cost_volume(
        direction_index=direction_index,
        fixed=fixed,
        moving=moving,
        displacement_mesh=displacement_mesh,
        sampling_spacing=sampling_spacing,
    )
    assert cost_volume.ndim == 4
    return cost_volume


def _mask_convex_cost_volume(
    cost_volume,
    fixed,
    sampling_spacing,
):
    """apply the mapping's validity mask on the convex lattice."""
    _, fixed_mask = mapping_values_and_mask(fixed)
    pooled_mask = F.avg_pool3d(
        fixed_mask.float(),
        sampling_spacing,
        stride=sampling_spacing,
    ) > 0.5
    assert tuple(cost_volume.shape[1:]) == tuple(pooled_mask.shape[2:])
    return cost_volume * pooled_mask[0, 0].to(cost_volume.dtype)


def _maybe_smooth_displacement(displacement, kernel_size, n_passes):
    """apply the configured number of displacement-smoothing passes."""
    assert kernel_size % 2 == 1, "displacement smoothing kernels must be odd"
    for _ in range(n_passes):
        displacement = F.avg_pool3d(
            displacement,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )
    return displacement


def _diffusion_regularizer(displacement, weight):
    return float(weight) * (
        (displacement[0, :, 1:, :] - displacement[0, :, :-1, :]).square().mean()
        + (displacement[0, 1:, :, :] - displacement[0, :-1, :, :]).square().mean()
        + (displacement[0, :, :, 1:] - displacement[0, :, :, :-1]).square().mean()
    )


def _warp_with_displacement(image, displacement):
    spatial_shape = tuple(int(value) for value in image.shape[2:])
    identity = F.affine_grid(
        torch.eye(3, 4, device=image.device, dtype=torch.float32).unsqueeze(0),
        (1, 1, *spatial_shape),
        align_corners=False,
    )
    scale = image.new_tensor(
        [(value - 1) / 2 for value in spatial_shape]
    ).view(1, 1, 1, 1, 3)
    normalized = (displacement.permute(0, 2, 3, 4, 1) / scale).flip(-1)
    return F.grid_sample(
        image.float(),
        identity + normalized.float(),
        align_corners=False,
        mode="bilinear",
    )


def _warp_mapping(image, displacement, use_mask):
    """warp one mapping's values and mask on its current tensor grid."""
    values, mask = mapping_values_and_mask(image)
    warped_values = _warp_with_displacement(values, displacement)
    warped_mask = (
        _warp_with_displacement(mask.float(), displacement) > 0.999
        if use_mask
        else torch.ones_like(warped_values[:, :1], dtype=torch.bool)
    )
    return mapping_from_values(warped_values, image, warped_mask)


class ConvexAdamSolver(RegistrationSolver):
    name = "convex_adam"

    def __init__(self, registration_cfg, device, convex_stage_metric):
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)
        self.convex_stage_metric = convex_stage_metric

    def register(self, metric, sample, sample_dir):
        solver_cfg = self.registration_cfg.solver
        use_masks = bool(self.registration_cfg.dataset.use_masks)
        fixed_nifti_affine = sample["fixed_nifti_affine"]
        moving_nifti_affine = sample["moving_nifti_affine"]
        preprocess_spatial_multiple = lcm(
            int(metric.preprocess_spatial_multiple),
            (
                1
                if self.convex_stage_metric is None
                else int(self.convex_stage_metric.preprocess_spatial_multiple)
            ),
        )
        sample, padding = _pad_registration_sample(
            sample,
            lcm(
                int(solver_cfg.grid_spacing),
                int(solver_cfg.adam_grid_spacing),
                preprocess_spatial_multiple,
            ),
        )
        fixed_mapping = registration_sample_mapping(
            sample=sample,
            role="fixed",
            device=self.device,
            use_masks=use_masks,
        )
        moving_mapping = registration_sample_mapping(
            sample=sample,
            role="moving",
            device=self.device,
            use_masks=use_masks,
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
        moving = resample_mapping(moving, fixed.coordinate_system)
        fixed_values = mapping_values(fixed)
        moving_values = mapping_values(moving)
        assert fixed_values.shape == moving_values.shape, (
            "ConvexAdam metric inputs must match"
        )
        assert fixed_values.ndim == 5 and fixed_values.shape[0] == 1
        dtype = {
            "float16": torch.float16,
            "float32": torch.float32,
        }[str(solver_cfg.dtype)]
        convex_metric = (
            metric if self.convex_stage_metric is None else self.convex_stage_metric
        )
        convex_fixed, convex_moving = (
            (fixed, moving)
            if convex_metric is metric
            else (
                convex_metric.preprocess(
                    fixed_mapping,
                    role="fixed",
                    mapping_filter=identity_mapping_filter,
                ),
                resample_mapping(
                    convex_metric.preprocess(
                        moving_mapping,
                        role="moving",
                        mapping_filter=identity_mapping_filter,
                    ),
                    fixed.coordinate_system,
                ),
            )
        )
        assert mapping_values(convex_fixed).shape[2:] == fixed_values.shape[2:]
        assert mapping_values(convex_moving).shape[2:] == moving_values.shape[2:]
        convex_metric.initialize_pair(
            fixed=convex_fixed,
            moving=convex_moving,
        )
        convex_metric.maybe_fit_for_fixed_deformation(
            fixed=convex_fixed,
            moving=convex_moving,
        )
        displacement = _initial_displacement(
            metric=convex_metric,
            fixed=convex_fixed,
            moving=convex_moving,
            solver_cfg=solver_cfg,
            dtype=dtype,
        )

        history = []
        debug_warped = []
        debug_steps = {
            int(value) for value in self.registration_cfg.visualization.step_indices
        }
        moving_output = (
            moving_mapping.modify_sampler(
                LinearInterpolator(extrapolation_mode="zeros")
            )
            .resample_to(fixed.coordinate_system)
            .sample()
            .generate_values()
        )
        grid_sp_adam = int(solver_cfg.adam_grid_spacing)
        spatial_shape = tuple(int(value) for value in fixed_values.shape[2:])
        for size in spatial_shape:
            assert size % grid_sp_adam == 0, (
                "ConvexAdam spatial sizes must be divisible by adam_grid_spacing"
            )
        adam_shape = tuple(value // grid_sp_adam for value in spatial_shape)
        with torch.no_grad():
            fixed_adam = downsample_mapping(fixed, grid_sp_adam)
            moving_adam = downsample_mapping(moving, grid_sp_adam)
        metric.initialize_pair(
            fixed=fixed_adam,
            moving=moving_adam,
        )
        metric_optimizers = metric.optimizers()
        initial_warped = _warp_mapping(moving, displacement, use_mask=use_masks)
        metric.initialize_fixed_cache(fixed)
        convex_visualization_dir = maybe_create_metric_stage_visualization_dir(
            sample_dir=sample_dir,
            stage_name="convex",
        )
        with torch.no_grad():
            initial_loss = metric.loss(
                fixed,
                initial_warped,
                cache_key=0,
                visualization_dir=convex_visualization_dir,
            )
        history.append(
            {
                "step": 0,
                "stage": "convex",
                "stage_step": 0,
                "loss": float(initial_loss),
            }
        )
        if 0 in debug_steps:
            debug_warped.append(
                {
                    "step": 0,
                    "warped_moving": _crop_spatial(
                        _warp_with_displacement(moving_output, displacement),
                        padding,
                    ).detach().cpu(),
                    "displacement": _evaluator_displacement(
                        displacement,
                        padding,
                        fixed_nifti_affine,
                        moving_nifti_affine,
                    ),
                }
            )

        n_iterations = int(solver_cfg.n_iterations)
        if n_iterations > 0:
            adam_visualization_dir = maybe_create_metric_stage_visualization_dir(
                sample_dir=sample_dir,
                stage_name="adam",
            )
            metric.initialize_fixed_cache(fixed_adam)
            displacement_low = F.interpolate(
                displacement,
                size=adam_shape,
                mode="trilinear",
                align_corners=False,
            )
            net = nn.Sequential(
                nn.Conv3d(3, 1, adam_shape, bias=False)
            ).to(self.device)
            net[0].weight.data[:] = displacement_low / grid_sp_adam
            optimizer = torch.optim.Adam(
                net.parameters(),
                lr=float(solver_cfg.learning_rate),
                betas=tuple(float(value) for value in solver_cfg.adam_betas),
                eps=float(solver_cfg.adam_epsilon),
                weight_decay=float(solver_cfg.adam_weight_decay),
            )
            identity = F.affine_grid(
                torch.eye(3, 4, device=self.device).unsqueeze(0),
                (1, 1, *adam_shape),
                align_corners=False,
            )
            scale = torch.tensor(
                [(value - 1) / 2 for value in adam_shape],
                device=self.device,
            ).unsqueeze(0)
            progress = tqdm(
                range(n_iterations),
                desc=f"{sample['sample_id']} | convex-adam",
                leave=False,
            )
            for iteration in progress:
                optimizer.zero_grad()
                for metric_optimizer in metric_optimizers:
                    metric_optimizer.zero_grad()
                disp_sample = _maybe_smooth_displacement(
                    net[0].weight,
                    int(solver_cfg.adam_smoothing_kernel),
                    int(solver_cfg.adam_smoothing_passes),
                ).permute(0, 2, 3, 4, 1)
                regularization = _diffusion_regularizer(
                    disp_sample,
                    solver_cfg.lambda_weight,
                )
                sampling_grid = identity.view(-1, 3) + (
                    disp_sample.reshape(-1, 3) / scale
                ).flip(1)
                moving_adam_values = mapping_values(moving_adam)
                moving_adam_mask = mapping_values_and_mask(moving_adam)[1]
                warped_moving_values = F.grid_sample(
                    moving_adam_values.float(),
                    sampling_grid.view(1, *adam_shape, 3).float(),
                    align_corners=False,
                    mode="bilinear",
                )
                warped_moving_mask = (
                    F.grid_sample(
                        moving_adam_mask.float(),
                        sampling_grid.view(1, *adam_shape, 3).float(),
                        align_corners=False,
                        mode="bilinear",
                    )
                    > 0.999
                    if use_masks
                    else torch.ones_like(
                        warped_moving_values[:, :1],
                        dtype=torch.bool,
                    )
                )
                warped_moving = mapping_from_values(
                    warped_moving_values,
                    moving_adam,
                    warped_moving_mask,
                )
                loss = metric.loss(
                    fixed=fixed_adam,
                    warped_moving=warped_moving,
                    cache_key=0,
                    visualization_dir=(
                        adam_visualization_dir if iteration == 0 else None
                    ),
                )
                loss.backward(retain_graph=True)
                loss = loss.detach()
                regularization.backward()
                optimizer.step()
                for metric_optimizer in metric_optimizers:
                    metric_optimizer.step()
                row = {
                    "step": iteration + 1,
                    "stage": "adam",
                    "stage_step": iteration,
                    "loss": float(loss.cpu()),
                    "total_loss": float((loss + regularization.detach()).cpu()),
                }
                history.append(row)
                displacement = F.interpolate(
                    disp_sample.detach().permute(0, 4, 1, 2, 3) * grid_sp_adam,
                    size=spatial_shape,
                    mode="trilinear",
                    align_corners=False,
                )
                if row["step"] in debug_steps:
                    debug_warped.append(
                        {
                            "step": row["step"],
                            "warped_moving": _crop_spatial(
                                _warp_with_displacement(moving_output, displacement),
                                padding,
                            ).detach().cpu(),
                            "displacement": _evaluator_displacement(
                                displacement,
                                padding,
                                fixed_nifti_affine,
                                moving_nifti_affine,
                            ),
                        }
                    )
                progress.set_postfix(loss=f"{row['loss']:.4f}")

        smoothing = int(solver_cfg.final_smoothing)
        if smoothing > 0:
            displacement = _maybe_smooth_displacement(
                displacement,
                smoothing,
                int(solver_cfg.final_smoothing_passes),
            )
        warped_metric = _warp_mapping(moving, displacement, use_mask=use_masks)
        metric.initialize_fixed_cache(fixed)
        with torch.no_grad():
            final_loss = metric.loss(fixed, warped_metric, cache_key=0)
        history.append(
            {
                "step": len(history),
                "stage": "adam" if n_iterations > 0 else "convex",
                "stage_step": n_iterations,
                "loss": float(final_loss.cpu()),
            }
        )
        warped_output = _crop_spatial(
            _warp_with_displacement(moving_output, displacement),
            padding,
        )
        displacement = _crop_spatial(displacement, padding)
        if history[-1]["step"] in debug_steps:
            debug_warped.append(
                {
                    "step": history[-1]["step"],
                    "warped_moving": warped_output.detach().cpu(),
                    "displacement": _evaluator_displacement(
                        displacement,
                        ((0, 0), (0, 0), (0, 0)),
                        fixed_nifti_affine,
                        moving_nifti_affine,
                    ),
                }
            )
        displacement_xyz = _evaluator_displacement(
            displacement,
            ((0, 0), (0, 0), (0, 0)),
            fixed_nifti_affine,
            moving_nifti_affine,
        )
        return {
            "affine": sample["initial_affine"].clone(),
            "displacement": displacement_xyz,
            "warped_moving": warped_output.detach().cpu(),
            "history": history,
            "debug_warped": debug_warped,
        }
