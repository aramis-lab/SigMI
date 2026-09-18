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
    disp_soft = coupled_convex(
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
        reverse_soft = coupled_convex(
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


def _least_trimmed_affine(
    fixed_points,
    moving_points,
    n_iterations,
    trim_fraction,
):
    """fit a robust fixed-to-moving affine transform in normalized space."""
    assert fixed_points.ndim == 2 and fixed_points.shape[1] == 3
    assert moving_points.shape == fixed_points.shape
    assert len(fixed_points) >= 4
    assert n_iterations > 0
    assert 0 < trim_fraction <= 1
    retained_count = max(4, int(len(fixed_points) * trim_fraction))
    fixed_homogeneous = torch.cat(
        (fixed_points, torch.ones_like(fixed_points[:, :1])),
        dim=1,
    ).float()
    moving_points_float = moving_points.float()
    retained = torch.arange(len(fixed_points), device=fixed_points.device)
    solution = None
    for _ in range(n_iterations):
        solution = torch.linalg.lstsq(
            fixed_homogeneous[retained],
            moving_points_float[retained],
        ).solution
        residual = torch.linalg.vector_norm(
            moving_points_float - fixed_homogeneous @ solution,
            dim=1,
        )
        retained = torch.topk(
            residual,
            retained_count,
            largest=False,
        ).indices
    assert solution is not None
    return solution.t().to(fixed_points.dtype)


def _find_rigid_3d(fixed_points, moving_points):
    """copy the ReMIND2Reg baseline's fixed-to-moving rigid estimator."""
    fixed_mean = fixed_points[:, :3].mean(0)
    moving_mean = moving_points[:, :3].mean(0)
    u, _, v = torch.svd(
        torch.matmul(
            (fixed_points[:, :3] - fixed_mean).t(),
            moving_points[:, :3] - moving_mean,
        )
    )
    reflection = torch.eye(v.shape[0], device=fixed_points.device)
    reflection[-1, -1] = torch.det(torch.matmul(v, u.t()))
    rotation = torch.matmul(torch.matmul(v, reflection), u.t())
    translation = moving_mean - torch.matmul(rotation, fixed_mean)
    transform = torch.eye(4, device=fixed_points.device)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _least_trimmed_rigid(fixed_points, moving_points, n_iterations):
    """copy ReMIND2Reg's iterative half-trimmed rigid field fit."""
    assert fixed_points.ndim == 2 and fixed_points.shape[1] == 4
    assert moving_points.shape == fixed_points.shape
    assert n_iterations > 0
    retained = torch.arange(fixed_points.shape[0], device=fixed_points.device)
    for _ in range(n_iterations):
        transform = _find_rigid_3d(
            fixed_points[retained],
            moving_points[retained],
        ).t()
        residual = torch.sqrt(
            torch.sum(
                torch.pow(moving_points - torch.mm(fixed_points, transform), 2),
                1,
            )
        )
        _, retained = torch.topk(
            residual,
            fixed_points.shape[0] // 2,
            largest=False,
        )
    return transform.t()


def _affine_displacement(sample, displacement, affine_cfg):
    """fit the ReMIND2Reg baseline's robust field transform as affine."""
    # Source copied from ReubenDo/ReMIND2Reg@f1974de, run_convexadam.py:
    # https://github.com/ReubenDo/ReMIND2Reg/blob/f1974de9cb7fd9cb277d06aaa792dbff4b2d1e6b/convexAdam/run_convexadam.py
    # The vendored byte-identical source is
    # eval/registration/remind2reg_2025_upstream/run_convexadam.py. Only the
    # fitted transform class changes from rigid to affine; non-ReMIND datasets
    # without an explicit fixed mask use the baseline's fixed-image > 0 mask.
    assert displacement.ndim == 4 and displacement.shape[0] == 3
    spatial_shape = tuple(int(value) for value in displacement.shape[1:])
    assert tuple(sample["fixed"].shape[2:]) == spatial_shape
    fixed_mask = sample["fixed_mask"]
    if fixed_mask is None:
        fixed_mask = sample["fixed"] > 0
    fixed_mask = fixed_mask.to(device=displacement.device)
    assert fixed_mask.shape == (1, 1, *spatial_shape)
    grid_spacing = int(affine_cfg.grid_spacing)
    pooled_mask = F.avg_pool3d(
        fixed_mask.float(),
        grid_spacing,
        stride=grid_spacing,
    ) > float(affine_cfg.mask_threshold)
    pooled_shape = tuple(int(value) for value in pooled_mask.shape[2:])
    identity_matrix = torch.eye(
        3,
        4,
        device=displacement.device,
        dtype=displacement.dtype,
    ).unsqueeze(0)
    identity = F.affine_grid(
        identity_matrix,
        (1, 1, *spatial_shape),
        align_corners=False,
    )
    scale = displacement.new_tensor(
        [(value - 1) / 2 for value in spatial_shape]
    ).view(1, 1, 1, 1, 3)
    normalized_displacement = (
        displacement.unsqueeze(0).permute(0, 2, 3, 4, 1) / scale
    ).flip(-1)
    deformed = identity + normalized_displacement
    sampled_grid = F.affine_grid(
        identity_matrix,
        (1, 1, *pooled_shape),
        align_corners=False,
    ).reshape(-1, 3)[pooled_mask.reshape(-1)]
    assert len(sampled_grid) >= 4, (
        "robust affine fit requires at least four valid sampled points"
    )
    fixed_points = F.grid_sample(
        identity.permute(0, 4, 1, 2, 3),
        sampled_grid.reshape(1, -1, 1, 1, 3),
        align_corners=False,
    ).reshape(3, -1).t()
    moving_points = F.grid_sample(
        deformed.permute(0, 4, 1, 2, 3),
        sampled_grid.reshape(1, -1, 1, 1, 3),
        align_corners=False,
    ).reshape(3, -1).t()
    affine = _least_trimmed_affine(
        fixed_points=fixed_points,
        moving_points=moving_points,
        n_iterations=int(affine_cfg.n_iterations),
        trim_fraction=float(affine_cfg.trim_fraction),
    )
    affine_grid = F.affine_grid(
        affine.unsqueeze(0),
        (1, 1, *spatial_shape),
        align_corners=False,
    )
    return (
        (affine_grid - identity).flip(-1) * scale
    ).permute(0, 4, 1, 2, 3)[0].contiguous()


def _rigid_displacement(sample, displacement, rigid_cfg):
    """run the original ReMIND2Reg robust rigid fit on the final field."""
    # Source copied from ReubenDo/ReMIND2Reg@f1974de, run_convexadam.py:
    # https://github.com/ReubenDo/ReMIND2Reg/blob/f1974de9cb7fd9cb277d06aaa792dbff4b2d1e6b/convexAdam/run_convexadam.py
    # The estimator, 15-round half trimming, field sampling, fixed-mask
    # threshold, and align_corners=False convention match the source method.
    assert displacement.ndim == 4 and displacement.shape[0] == 3
    spatial_shape = tuple(int(value) for value in displacement.shape[1:])
    assert tuple(sample["fixed"].shape[2:]) == spatial_shape
    fixed_mask = (sample["fixed"] > 0).to(device=displacement.device)
    assert fixed_mask.shape == (1, 1, *spatial_shape)
    grid_spacing = int(rigid_cfg.grid_spacing)
    pooled_mask = F.avg_pool3d(
        fixed_mask.float(),
        grid_spacing,
        stride=grid_spacing,
    ) > float(rigid_cfg.mask_threshold)
    pooled_shape = tuple(int(value) for value in pooled_mask.shape[2:])
    identity_matrix = torch.eye(
        3,
        4,
        device=displacement.device,
        dtype=displacement.dtype,
    ).unsqueeze(0)
    identity = F.affine_grid(
        identity_matrix,
        (1, 1, *spatial_shape),
        align_corners=False,
    )
    scale = displacement.new_tensor(
        [(value - 1) / 2 for value in spatial_shape]
    ).view(1, 1, 1, 1, 3)
    normalized_displacement = (
        displacement.unsqueeze(0).permute(0, 2, 3, 4, 1) / scale
    ).flip(-1)
    deformed = identity + normalized_displacement
    sampled_grid = F.affine_grid(
        identity_matrix,
        (1, 1, *pooled_shape),
        align_corners=False,
    ).reshape(-1, 3)[pooled_mask.reshape(-1)]
    fixed_points = F.grid_sample(
        identity.permute(0, 4, 1, 2, 3),
        sampled_grid.reshape(1, -1, 1, 1, 3),
        align_corners=False,
    ).reshape(3, -1).t()
    moving_points = F.grid_sample(
        deformed.permute(0, 4, 1, 2, 3),
        sampled_grid.reshape(1, -1, 1, 1, 3),
        align_corners=False,
    ).reshape(3, -1).t()
    fixed_points = torch.cat(
        (fixed_points, torch.ones_like(fixed_points[:, :1])),
        dim=1,
    )
    moving_points = torch.cat(
        (moving_points, torch.ones_like(moving_points[:, :1])),
        dim=1,
    )
    rigid = _least_trimmed_rigid(
        fixed_points=fixed_points,
        moving_points=moving_points,
        n_iterations=int(rigid_cfg.n_iterations),
    )
    rigid_grid = F.affine_grid(
        rigid[:3].unsqueeze(0),
        (1, 1, *spatial_shape),
        align_corners=False,
    )
    return (
        (rigid_grid - identity).flip(-1) * scale
    ).permute(0, 4, 1, 2, 3)[0].contiguous()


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


def _warp_with_evaluator_displacement(image, displacement):
    """warp an original-grid image with a fixed-to-moving voxel field."""
    assert image.ndim == 5 and image.shape[:2] == (1, 1)
    assert displacement.ndim == 4 and displacement.shape[0] == 3
    fixed_shape = tuple(int(value) for value in displacement.shape[1:])
    moving_shape = tuple(int(value) for value in image.shape[2:])
    voxel_axes = [
        torch.arange(size, device=displacement.device, dtype=displacement.dtype)
        for size in fixed_shape
    ]
    fixed_voxels = torch.stack(
        torch.meshgrid(*voxel_axes, indexing="ij"),
        dim=-1,
    )
    moving_voxels = fixed_voxels + displacement.permute(1, 2, 3, 0)
    half_fov = displacement.new_tensor(
        [(value - 1) / 2 for value in moving_shape]
    )
    assert torch.all(half_fov > 0)
    sampling_grid = (moving_voxels / half_fov - 1).flip(-1)
    return F.grid_sample(
        image.to(device=displacement.device, dtype=displacement.dtype),
        sampling_grid.unsqueeze(0),
        align_corners=True,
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
        output_sample = sample
        solver_cfg = self.registration_cfg.solver
        use_masks = bool(self.registration_cfg.solver.use_masks)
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
        affine_fit_enabled = bool(solver_cfg.affine_fit.enabled)
        rigid_fit_enabled = bool(solver_cfg.rigid_fit.enabled)
        assert not (affine_fit_enabled and rigid_fit_enabled), (
            "affine_fit and rigid_fit are mutually exclusive"
        )
        post_fit_stage = (
            "affine_fit"
            if affine_fit_enabled
            else "rigid_fit" if rigid_fit_enabled else None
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
        if sample_dir is not None and (
            int(solver_cfg.n_iterations) > 0 or post_fit_stage is not None
        ):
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
                "stage": (
                    post_fit_stage
                    if post_fit_stage is not None
                    else "adam" if n_iterations > 0 else "convex"
                ),
                "stage_step": 0 if post_fit_stage is not None else n_iterations,
                "loss": float(final_loss.cpu()),
                "loss_before_postprocess": post_fit_stage is not None,
            }
        )
        warped_output = _crop_spatial(
            _warp_with_displacement(moving_output, displacement),
            padding,
        )
        displacement = _crop_spatial(displacement, padding)
        displacement_xyz = _evaluator_displacement(
            displacement,
            ((0, 0), (0, 0), (0, 0)),
            fixed_nifti_affine,
            moving_nifti_affine,
        )
        if affine_fit_enabled:
            displacement_xyz = _affine_displacement(
                sample=output_sample,
                displacement=displacement_xyz,
                affine_cfg=solver_cfg.affine_fit,
            )
        elif rigid_fit_enabled:
            displacement_xyz = _rigid_displacement(
                sample=output_sample,
                displacement=displacement_xyz,
                rigid_cfg=solver_cfg.rigid_fit,
            )
        if post_fit_stage is not None:
            warped_output = _warp_with_evaluator_displacement(
                image=output_sample["moving"],
                displacement=displacement_xyz,
            )
        if sample_dir is not None:
            debug_warped.append(
                {
                    "step": history[-1]["step"],
                    "warped_moving": warped_output.detach().cpu(),
                    "displacement": displacement_xyz,
                }
            )
        return {
            "affine": sample["initial_affine"].clone(),
            "displacement": displacement_xyz,
            "warped_moving": warped_output.detach().cpu(),
            "history": history,
            "debug_warped": debug_warped,
        }
