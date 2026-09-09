from functools import partial
from typing import Sequence

from composable_mapping import (
    Center,
    CoordinateSystem,
    CubicSplineSampler,
    DataFormat,
    GridComposableMapping,
    LimitDirection,
    LinearInterpolator,
    OriginalFOV,
    OriginalShape,
    clear_sampling_cache,
    estimate_coordinate_mapping_spatial_derivatives,
    samplable_volume,
    sampling_cache,
)
import torch
from torch import device as torch_device
from torch import stack, tensor
from torch.cuda import set_device as set_cuda_device
from torch.nn import Module
from torch.optim import Adam
from tqdm import tqdm

from eval.registration.artifact_utils import (
    maybe_create_metric_stage_visualization_dir,
)
from eval.metrics.exceptions import EmptyMetricOverlapError
from eval.registration.mapping_utils import (
    inner_grid_coordinate_system,
    moving_voxel_displacement,
    registration_sample_mapping,
    smooth_mapping,
)
from eval.metrics.interface import Metric
from eval.registration.solvers.interface import RegistrationSolver
from eval.registration.locor_upstream.affine_transformation import (
    AffineTransformationTypeDefinition,
)
from eval.registration.locor_upstream.bounding_box import optimal_coordinates
from eval.registration.locor_upstream.registration import (
    _normalizing_affine,
    _restrict_moving_to_masked_region,
)
from eval.registration.locor_upstream.regularization import BendingEnergy
from eval.registration.locor_upstream.symmetric_deformation_model import (
    SymmetricDeformationModel,
)
from eval.registration.locor_upstream.transformation_modules import (
    AffineTransformationParameters,
    SplineParameters,
)


_TRANSFORMATION_TYPES = {
    "affine": AffineTransformationTypeDefinition.full,
    "rigid": AffineTransformationTypeDefinition.rigid,
}


def _diffusion_regularization(mapping):
    """calculate diffusion loss"""
    n_dims = len(mapping.coordinate_system.spatial_shape)
    loss = torch.zeros(
        1,
        device=mapping.coordinate_system.device,
        dtype=mapping.coordinate_system.dtype,
    )
    for spatial_dim in range(n_dims):
        dim_gradients = estimate_coordinate_mapping_spatial_derivatives(
            mapping,
            spatial_dim=spatial_dim,
            target=mapping.coordinate_system.reformat(
                spatial_shape=[
                    OriginalShape() - 1 if dim == spatial_dim else OriginalShape()
                    for dim in range(n_dims)
                ]
            ),
            sampler=LinearInterpolator(
                limit_direction=LimitDirection.left(),
                mask_extrapolated_regions=False,
            ),
        ).generate_values()
        constant_dim_subtraction = torch.zeros(
            n_dims,
            dtype=dim_gradients.dtype,
            device=dim_gradients.device,
        )
        constant_dim_subtraction[spatial_dim] = 1.0
        constant_dim_subtraction = constant_dim_subtraction.view(
            -1, *(1,) * n_dims
        )
        dim_gradients = dim_gradients - constant_dim_subtraction
        loss = loss + dim_gradients.square().mean()
    return (loss / n_dims).mean()


_REGULARIZATION_LOSSES = {
    "bending_energy": BendingEnergy(),
    "diffusion": _diffusion_regularization,
}


def _preprocess_metric_mapping(
    metric,
    image,
    role,
    sampling_spacing,
    output_coordinate_system,
    smoothing_truncate,
):
    """apply the solver's stage filter inside one metric preprocessing call."""
    return metric.preprocess(
        image,
        role=role,
        mapping_filter=partial(
            smooth_mapping,
            sampling_spacing=sampling_spacing,
            truncate_at_n_stds=smoothing_truncate,
        ),
        output_coordinate_system=output_coordinate_system,
    )


def _active_direction_items(
    metric,
    registration_inputs,
    initial_deformations,
    bidirectional_for_symmetric_metrics,
):
    """select objective orientations from metric symmetry and solver policy."""
    direction_items = list(enumerate(zip(registration_inputs, initial_deformations)))
    if metric.is_symmetric and not bidirectional_for_symmetric_metrics:
        return direction_items[:1]
    return direction_items


def _require_nonempty_stage_mask(mask, description):
    """reject a registration stage with no valid spatial support."""
    if not bool(mask.any()):
        raise EmptyMetricOverlapError(
            f"{description} has no valid voxels in the current stage coordinates"
        )


def _regularization_weight(solver_cfg, stage_cfg, fixed_spacing):
    """calculate the configured dense-stage regularization weight."""
    weight = (
        float(solver_cfg.regularization_base_weight)
        * float(stage_cfg.regularization_weight_multiplier)
    )
    if solver_cfg.regularization.scale_weight_by_image_sampling_spacing_squared:
        weight *= (
            float(stage_cfg.image_sampling_spacing_multiplier)
            * fixed_spacing.amin().item()
        ) ** 2
    return weight


def _initialize_metric_registration_stage(
    initial_deformations,
    fixed,
    moving,
    stage_cfg,
    solver_cfg,
    metric,
    device,
):
    """initialize one SVF stage while the metric prepares its images."""
    registration_inputs = []
    for initial_deformation in initial_deformations:
        inverse = initial_deformation.inverse
        fixed_stage = (moving if inverse else fixed).cast(device=device)
        moving_stage = (fixed if inverse else moving).cast(device=device)
        deformation_coordinate_system = fixed.coordinate_system.cast(device=device)
        sampling_spacing = (
            float(stage_cfg.image_sampling_spacing_multiplier)
            * fixed_stage.coordinate_system.grid_spacing_cpu()
        ).to(dtype=fixed_stage.dtype)
        smoothing_truncate = float(solver_cfg.image_smoothing_truncate)
        fixed_stage = _preprocess_metric_mapping(
            metric=metric,
            image=fixed_stage,
            role="fixed",
            sampling_spacing=sampling_spacing,
            output_coordinate_system=inner_grid_coordinate_system(fixed_stage),
            smoothing_truncate=smoothing_truncate,
        )
        moving_stage = _preprocess_metric_mapping(
            metric=metric,
            image=moving_stage,
            role="moving",
            sampling_spacing=sampling_spacing,
            output_coordinate_system=inner_grid_coordinate_system(moving_stage),
            smoothing_truncate=smoothing_truncate,
        )
        deformation_to_moving, _ = initial_deformation.build_full_deformation(
            deformation_coordinate_system
        )
        warped_moving = moving_stage @ deformation_to_moving
        moving_stage = _restrict_moving_to_masked_region(moving_stage)
        fixed_coordinate_system = fixed_stage.coordinate_system.reformat(
            voxel_size=sampling_spacing,
            reference=Center(),
            spatial_shape=OriginalFOV(fitting_method="ceil"),
        )
        fixed_stage_mask = fixed_stage.sample_to(
            fixed_coordinate_system
        ).generate_mask()[0, 0]
        warped_moving_mask = warped_moving.sample_to(
            fixed_coordinate_system
        ).generate_mask()[0, 0]
        _require_nonempty_stage_mask(fixed_stage_mask, "fixed image")
        if stage_cfg.sampling_coordinates_padding is not None:
            _require_nonempty_stage_mask(warped_moving_mask, "warped moving image")
        fixed_coordinate_system = optimal_coordinates(
            masks_and_paddings=[
                (fixed_stage_mask, 0),
                (
                    warped_moving_mask,
                    stage_cfg.sampling_coordinates_padding,
                ),
            ],
            original_coordinates=fixed_coordinate_system,
        )
        fixed_stage = fixed_stage.resample_to(fixed_coordinate_system)
        registration_inputs.append((fixed_stage, moving_stage))
    return registration_inputs


class MultiResSVFSolver(RegistrationSolver):
    """run the multi-resolution SVF solver used by LoCoR."""

    name = "multires_svf"

    def __init__(self, registration_cfg, device):
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)

    def register(self, metric, sample, sample_dir):
        device = self.device
        use_masks = self.registration_cfg.dataset.use_masks
        if use_masks:
            assert sample["fixed_mask"] is not None
            assert sample["moving_mask"] is not None
        fixed = registration_sample_mapping(
            sample,
            role="fixed",
            device="cpu",
            use_masks=use_masks,
        )
        moving = registration_sample_mapping(
            sample,
            role="moving",
            device="cpu",
            use_masks=use_masks,
        )
        solver_cfg = self.registration_cfg.solver
        bidirectional_for_symmetric_metrics = (
            self.registration_cfg.solver.bidirectional_for_symmetric_metrics
        )
        debug_steps = {
            int(v) for v in self.registration_cfg.visualization.step_indices
        }
        (
            (deformation_to_moving, _),
            history,
            debug_warped,
        ) = register_multires_svf(
            fixed=fixed,
            moving=moving,
            solver_cfg=solver_cfg,
            metric=metric,
            bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
            debug_steps=debug_steps,
            devices=[device],
            sample_dir=sample_dir,
        )
        moving = moving.cast(device=deformation_to_moving.device).modify_sampler(
            LinearInterpolator(extrapolation_mode="zeros")
        )
        warped_moving_mapping = (moving @ deformation_to_moving).resample_to(
            fixed.coordinate_system.cast(device=deformation_to_moving.device)
        )
        warped_moving = (
            warped_moving_mapping.sample().generate_values().detach().cpu().float()
        )

        displacement = moving_voxel_displacement(
            deformation_to_moving,
            moving,
        )
        solution = {
            "affine": sample["initial_affine"].clone(),
            "displacement": displacement[0].detach().cpu().contiguous().float(),
            "warped_moving": warped_moving,
            "history": history,
            "debug_warped": debug_warped,
        }
        return solution


def register_multires_svf(
    fixed: GridComposableMapping,
    moving: GridComposableMapping,
    solver_cfg,
    metric: Metric,
    bidirectional_for_symmetric_metrics: bool,
    debug_steps: set[int],
    devices: Sequence[torch_device] | None = None,
    sample_dir=None,
) -> tuple[
    tuple[GridComposableMapping, GridComposableMapping],
    list[dict],
    list[dict],
]:
    """run multi-resolution SVF registration with a pluggable metric."""
    if devices is None or not devices:
        devices = [fixed.device]
    assert len(devices) == 1, (
        "split MultiResSVF registration currently supports one device"
    )
    history: list[dict] = []
    debug_warped: list[dict] = []
    deformations = _register(
        rank=None,
        fixed=fixed,
        moving=moving,
        solver_cfg=solver_cfg,
        metric=metric,
        bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
        device=devices[0],
        history=history,
        debug_steps=debug_steps,
        debug_warped=debug_warped,
        sample_dir=sample_dir,
    )
    return tuple(deformations), history, debug_warped


def _register(
    rank: int | None,
    fixed: GridComposableMapping,
    moving: GridComposableMapping,
    solver_cfg,
    metric: Metric,
    bidirectional_for_symmetric_metrics: bool,
    device: torch_device,
    history: list[dict],
    debug_steps: set[int],
    debug_warped: list[dict],
    sample_dir,
):
    # An aborted stage skips its normal cleanup. Never reuse its cached geometry.
    clear_sampling_cache()

    if device.type == "cuda":
        set_cuda_device(device)
    process_rank_postfix = "" if rank is None else f" (process {rank})"

    initialization_stage_cfg = (
        solver_cfg.initial
        if solver_cfg.initial.enabled
        else solver_cfg.dense_stages[0]
    )
    initialization_sampling_spacing = (
        float(initialization_stage_cfg.image_sampling_spacing_multiplier)
        * fixed.coordinate_system.grid_spacing_cpu()
    ).to(dtype=fixed.dtype)
    initialization_fixed = fixed.cast(device=device)
    initialization_moving = moving.cast(device=device)
    initialization_fixed = _preprocess_metric_mapping(
        metric=metric,
        image=initialization_fixed,
        role="fixed",
        sampling_spacing=initialization_sampling_spacing,
        output_coordinate_system=inner_grid_coordinate_system(initialization_fixed),
        smoothing_truncate=float(solver_cfg.image_smoothing_truncate),
    )
    initialization_moving = _preprocess_metric_mapping(
        metric=metric,
        image=initialization_moving,
        role="moving",
        sampling_spacing=initialization_sampling_spacing,
        output_coordinate_system=inner_grid_coordinate_system(initialization_moving),
        smoothing_truncate=float(solver_cfg.image_smoothing_truncate),
    )
    metric.initialize_pair(
        fixed=initialization_fixed,
        moving=initialization_moving,
    )

    deformations: list[SymmetricDeformationModel] = []
    full_deformation_fixed_grids: list[CoordinateSystem] = []
    if rank in (0, None):
        deformations.append(SymmetricDeformationModel())
        full_deformation_fixed_grids.append(fixed.coordinate_system.cast(device=device))
    if rank in (1, None):
        deformations.append(SymmetricDeformationModel(inverse=True))
        full_deformation_fixed_grids.append(moving.coordinate_system.cast(device=device))

    if solver_cfg.initial.enabled:
        stage_name = "initial"
        print(f"Starting initial stage{process_rank_postfix}")
        deformations = _register_initial_transformation(
            initial_deformations=deformations,
            fixed=fixed,
            moving=moving,
            stage_cfg=solver_cfg.initial,
            solver_cfg=solver_cfg,
            metric=metric,
            bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
            device=device,
            rank=rank,
            history=history,
            debug_steps=debug_steps,
            debug_warped=debug_warped,
            sample_dir=sample_dir,
            stage_name=stage_name,
        )

    for index, dense_stage_cfg in enumerate(solver_cfg.dense_stages):
        print(f"Starting dense stage {index + 1}{process_rank_postfix}")
        deformations = _register_dense(
            initial_deformations=deformations,
            fixed=fixed,
            moving=moving,
            stage_cfg=dense_stage_cfg,
            solver_cfg=solver_cfg,
            metric=metric,
            bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
            device=device,
            rank=rank,
            history=history,
            debug_steps=debug_steps,
            debug_warped=debug_warped,
            stage_name=f"dense_{index + 1}",
            sample_dir=sample_dir,
        )

    output_deformations: list[GridComposableMapping] = []
    deformation_coordinate_system = fixed.coordinate_system.cast(device=device)
    for deformation, full_deformation_fixed_grid in zip(
        deformations,
        full_deformation_fixed_grids,
    ):
        full_deformation, _ = deformation.build_full_deformation(
            deformation_coordinate_system
        )
        output_deformations.append(
            full_deformation.assign_coordinates(full_deformation_fixed_grid)
        )
    return output_deformations


def _register_initial_transformation(
    initial_deformations: Sequence[SymmetricDeformationModel],
    fixed: GridComposableMapping,
    moving: GridComposableMapping,
    stage_cfg,
    solver_cfg,
    metric: Metric,
    bidirectional_for_symmetric_metrics: bool,
    device: torch_device,
    rank: int | None,
    history: list[dict],
    debug_steps: set[int],
    debug_warped: list[dict],
    sample_dir,
    stage_name: str,
) -> list[SymmetricDeformationModel]:
    transformation_type = _TRANSFORMATION_TYPES[
        str(stage_cfg.transformation_type)
    ]()
    affine_parameters = AffineTransformationParameters(
        n_dims=len(fixed.coordinate_system.spatial_shape),
        transformation_type=transformation_type,
    )
    affine_parameters.to(device=device, dtype=fixed.dtype)
    optimizer = Adam(
        affine_parameters.parameters(),
        lr=(
            float(solver_cfg.learning_rate_multiplier)
            * float(stage_cfg.transformation_learning_rate)
        ),
    )
    metric_optimizers = metric.optimizers()
    registration_inputs = _initialize_metric_registration_stage(
        initial_deformations=initial_deformations,
        fixed=fixed,
        moving=moving,
        stage_cfg=stage_cfg,
        solver_cfg=solver_cfg,
        metric=metric,
        device=device,
    )
    direction_items = _active_direction_items(
        metric=metric,
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
    )
    visualization_dirs = {
        direction_index: maybe_create_metric_stage_visualization_dir(
            sample_dir=sample_dir,
            stage_name=stage_name,
            direction_index=(
                direction_index if len(direction_items) > 1 else None
            ),
        )
        for direction_index, _ in direction_items
    }
    for direction_index, (
        (fixed_initialized, _),
        _,
    ) in direction_items:
        metric.initialize_fixed_cache(
            fixed_initialized,
            cache_key=direction_index,
        )
    normalizing_affine, inverse_normalizing_affine = _normalizing_affine(
        moving.coordinate_system.cast(device=device)
    )
    process_rank_postfix = "" if rank is None else f" (process {rank})"
    progress_bar = tqdm(range(int(stage_cfg.n_iterations)), position=rank)
    debug_initial_deformation = next(
        (
            initial_deformation
            for initial_deformation in initial_deformations
            if not initial_deformation.inverse
        ),
        None,
    )
    for stage_step in progress_bar:
        with sampling_cache():
            optimizer.zero_grad()
            for metric_optimizer in metric_optimizers:
                metric_optimizer.zero_grad()
            similarity_losses = []
            n_directions = len(direction_items)
            for direction_position, direction_item in enumerate(direction_items):
                direction_index, (
                    (fixed_initialized, moving_initialized),
                    initial_deformation,
                ) = direction_item
                updated_deformation = initial_deformation.set_affine(
                    affine_parameters=affine_parameters(),
                    affine_transformation_type=transformation_type,
                    normalizing_affine=normalizing_affine,
                    normalizing_affine_inverse=inverse_normalizing_affine,
                )
                warped_moving = (
                    moving_initialized @ updated_deformation.affine
                ).resample_to(fixed_initialized)
                similarity_loss = metric.loss(
                    fixed=fixed_initialized,
                    warped_moving=warped_moving,
                    cache_key=direction_index,
                    visualization_dir=(
                        visualization_dirs[direction_index]
                        if stage_step == 0
                        else None
                    ),
                )
                (similarity_loss / n_directions).backward(
                    retain_graph=direction_position < n_directions - 1
                )
                similarity_losses.append(similarity_loss.detach())
            loss = stack(similarity_losses).mean()
            optimizer.step()
            for metric_optimizer in metric_optimizers:
                metric_optimizer.step()
            history.append(
                {
                    "step": len(history),
                    "stage": stage_name,
                    "stage_step": int(stage_step),
                    "loss": float(loss.detach().cpu()),
                }
            )
            debug_deformation = None
            if history[-1]["step"] in debug_steps:
                assert debug_initial_deformation is not None, (
                    "MultiResSVF debug snapshots require the forward deformation"
                )
                debug_deformation = debug_initial_deformation.set_affine(
                    affine_parameters=(
                        affine_parameters.transformation_parameters.data
                    ),
                    affine_transformation_type=transformation_type,
                    normalizing_affine=normalizing_affine,
                    normalizing_affine_inverse=inverse_normalizing_affine,
                )
            _maybe_append_debug_warped(
                debug_warped=debug_warped,
                debug_steps=debug_steps,
                step=history[-1]["step"],
                deformation=debug_deformation,
                fixed=fixed,
                moving=moving,
                device=device,
            )
            progress_bar.set_description(f"Loss{process_rank_postfix}: {loss.item():.4e}")
    clear_sampling_cache()
    deformations = [
        initial_deformation.set_affine(
            affine_parameters=affine_parameters.transformation_parameters.data,
            affine_transformation_type=transformation_type,
            normalizing_affine=normalizing_affine,
            normalizing_affine_inverse=inverse_normalizing_affine,
        )
        for initial_deformation in initial_deformations
    ]
    return deformations


def _register_dense(
    initial_deformations: Sequence[SymmetricDeformationModel],
    fixed: GridComposableMapping,
    moving: GridComposableMapping,
    stage_cfg,
    solver_cfg,
    metric: Metric,
    bidirectional_for_symmetric_metrics: bool,
    device: torch_device,
    rank: int | None,
    history: list[dict],
    debug_steps: set[int],
    debug_warped: list[dict],
    stage_name: str,
    sample_dir,
) -> list[SymmetricDeformationModel]:
    deformation_coordinate_system = fixed.coordinate_system.cast(device=device)
    fixed_spacing = fixed.coordinate_system.grid_spacing_cpu()
    deformation_sampling_coordinate_system = deformation_coordinate_system.reformat(
        voxel_size=(
            float(stage_cfg.deformation_sampling_spacing_multiplier)
            * fixed_spacing
        ),
        reference=Center(),
        spatial_shape=OriginalFOV(fitting_method="ceil"),
    )
    spline_svf_coordinate_system = deformation_coordinate_system.reformat(
        voxel_size=float(stage_cfg.spline_grid_spacing_multiplier) * fixed_spacing,
        reference=Center(),
        spatial_shape=OriginalFOV(fitting_method="ceil") + 1,
    )
    spline_parameters: Module = SplineParameters(
        n_dims=len(fixed.coordinate_system.spatial_shape),
        spatial_shape=spline_svf_coordinate_system.spatial_shape,
    )
    spline_parameters.to(device=device, dtype=fixed.dtype)
    optimizer = Adam(
        spline_parameters.parameters(),
        lr=(
            float(solver_cfg.learning_rate_multiplier)
            * float(solver_cfg.base_dense_learning_rate)
            * float(stage_cfg.deformation_learning_rate_multiplier)
        ),
    )
    metric_optimizers = metric.optimizers()
    registration_inputs = _initialize_metric_registration_stage(
        initial_deformations=initial_deformations,
        fixed=fixed,
        moving=moving,
        stage_cfg=stage_cfg,
        solver_cfg=solver_cfg,
        metric=metric,
        device=device,
    )
    direction_items = _active_direction_items(
        metric=metric,
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
    )
    visualization_dirs = {
        direction_index: maybe_create_metric_stage_visualization_dir(
            sample_dir=sample_dir,
            stage_name=stage_name,
            direction_index=(
                direction_index if len(direction_items) > 1 else None
            ),
        )
        for direction_index, _ in direction_items
    }
    for direction_index, (
        (fixed_initialized, _),
        _,
    ) in direction_items:
        metric.initialize_fixed_cache(
            fixed_initialized,
            cache_key=direction_index,
        )
    process_rank_postfix = "" if rank is None else f" (process {rank})"
    progress_bar = tqdm(range(int(stage_cfg.n_iterations)), position=rank)
    regularization_weight = _regularization_weight(
        solver_cfg=solver_cfg,
        stage_cfg=stage_cfg,
        fixed_spacing=fixed_spacing,
    )
    regularization_loss = _REGULARIZATION_LOSSES[
        str(solver_cfg.regularization.loss)
    ]
    n_scalings_and_squarings = int(solver_cfg.n_scalings_and_squarings)
    debug_initial_deformation = next(
        (
            initial_deformation
            for initial_deformation in initial_deformations
            if not initial_deformation.inverse
        ),
        None,
    )
    for stage_step in progress_bar:
        with sampling_cache():
            optimizer.zero_grad()
            for metric_optimizer in metric_optimizers:
                metric_optimizer.zero_grad()
            update_svf = samplable_volume(
                spline_parameters(),
                coordinate_system=spline_svf_coordinate_system,
                data_format=DataFormat.voxel_displacements(),
                sampler=CubicSplineSampler(mask_extrapolated_regions=False),
            ).resample_to(
                deformation_sampling_coordinate_system,
            )
            similarity_losses = []
            regularization_losses = []
            n_directions = len(direction_items)
            for direction_index, (
                (fixed_initialized, moving_initialized),
                initial_deformation,
            ) in reversed(direction_items):
                updated_deformation = initial_deformation.update(
                    update_svf=update_svf,
                    n_scalings_and_squarings=n_scalings_and_squarings,
                )
                deformation_to_moving, deformation_to_moving_without_affine = (
                    updated_deformation.build_full_deformation(
                        deformation_sampling_coordinate_system
                    )
                )
                warped_moving = (
                    moving_initialized @ deformation_to_moving
                ).resample_to(fixed_initialized)
                similarity = metric.loss(
                    fixed=fixed_initialized,
                    warped_moving=warped_moving,
                    cache_key=direction_index,
                    visualization_dir=(
                        visualization_dirs[direction_index]
                        if stage_step == 0
                        else None
                    ),
                )
                (similarity / n_directions).backward(retain_graph=True)

                if not initial_deformation.inverse:
                    regularity = (
                        regularization_weight
                        * regularization_loss(
                            deformation_to_moving_without_affine
                        ).mean()
                    )
                else:
                    regularity = tensor(0.0, device=device, dtype=similarity.dtype)

                similarity_losses.append(similarity.detach())
                regularization_losses.append(regularity)
            mean_similarity_loss = stack(similarity_losses).mean()
            mean_regularization_loss = stack(regularization_losses).mean()
            loss = mean_similarity_loss + mean_regularization_loss

            mean_regularization_loss.backward()
            optimizer.step()
            for metric_optimizer in metric_optimizers:
                metric_optimizer.step()
            history.append(
                {
                    "step": len(history),
                    "stage": stage_name,
                    "stage_step": int(stage_step),
                    "loss": float(loss.detach().cpu()),
                    "similarity_loss": float(mean_similarity_loss.detach().cpu()),
                    "regularization_loss": float(
                        mean_regularization_loss.detach().cpu()
                    ),
                }
            )
            debug_deformation = None
            if history[-1]["step"] in debug_steps:
                assert debug_initial_deformation is not None, (
                    "MultiResSVF debug snapshots require the forward deformation"
                )
                debug_update_svf = samplable_volume(
                    spline_parameters.transformation_parameters.data,
                    coordinate_system=spline_svf_coordinate_system,
                    data_format=DataFormat.voxel_displacements(),
                    sampler=CubicSplineSampler(mask_extrapolated_regions=False),
                ).resample_to(
                    deformation_sampling_coordinate_system,
                )
                debug_deformation = debug_initial_deformation.update(
                    update_svf=debug_update_svf,
                    n_scalings_and_squarings=n_scalings_and_squarings,
                )
            _maybe_append_debug_warped(
                debug_warped=debug_warped,
                debug_steps=debug_steps,
                step=history[-1]["step"],
                deformation=debug_deformation,
                fixed=fixed,
                moving=moving,
                device=device,
            )
            progress_bar.set_description(
                f"Loss{process_rank_postfix}: {loss.item():.4e} "
                f"(sim: {mean_similarity_loss.item():.4e}, "
                f"reg: {float(mean_regularization_loss):.4e})"
            )
    final_update_svf = samplable_volume(
        spline_parameters.transformation_parameters.data,
        coordinate_system=spline_svf_coordinate_system,
        data_format=DataFormat.voxel_displacements(),
        sampler=CubicSplineSampler(mask_extrapolated_regions=False),
    ).resample_to(
        deformation_coordinate_system,
    )
    clear_sampling_cache()
    deformations = [
        initial_deformation.update(
            update_svf=final_update_svf,
            n_scalings_and_squarings=n_scalings_and_squarings,
        ).resample(deformation_coordinate_system)
        for initial_deformation in initial_deformations
    ]
    return deformations


def _maybe_append_debug_warped(
    debug_warped,
    debug_steps,
    step,
    deformation,
    fixed,
    moving,
    device,
):
    if step not in debug_steps:
        return
    assert deformation is not None, (
        "MultiResSVF debug snapshot needs fixed-direction deformation model"
    )
    fixed_coordinate_system = fixed.coordinate_system.cast(device=device)
    moving = moving.cast(device=device)
    deformation_to_moving, _ = deformation.build_full_deformation(
        fixed_coordinate_system
    )
    warped_moving = (moving @ deformation_to_moving).resample_to(
        fixed_coordinate_system
    )
    values = warped_moving.sample().generate_values()
    displacement = moving_voxel_displacement(
        deformation_to_moving,
        moving,
    )
    debug_warped.append(
        {
            "step": int(step),
            "warped_moving": values.detach().cpu().float(),
            "displacement": displacement[0]
            .detach()
            .cpu()
            .contiguous()
            .float(),
        }
    )
