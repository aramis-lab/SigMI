from dataclasses import dataclass
from typing import Sequence

from composable_mapping import (
    Center,
    CoordinateSystem,
    CubicSplineSampler,
    DataFormat,
    GridComposableMapping,
    LinearInterpolator,
    OriginalFOV,
    clear_sampling_cache,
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

from eval.registration.metrics.interface import RegistrationMetric, tensor_to_mapping
from eval.registration.solvers.interface import (
    RegistrationSolver,
    metric_stage_visualization_dir,
)
from eval.registration.locor_upstream.affine_transformation import (
    AffineTransformationTypeDefinition,
)
from eval.registration.locor_upstream.config_parameters import (
    AffineStageParameters,
    DenseStageParameters,
    RegistrationParameters,
    RegularizationParameters,
)
from eval.registration.locor_upstream.registration import (
    _normalizing_affine,
    _resample_reference,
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


@dataclass
class _StageImageParameters:
    """hold only the image-pyramid settings owned by the solver."""

    image_sampling_spacing: Sequence[int | float] | torch.Tensor
    sampling_coordinates_padding: int | None
    smoothing_truncate: float


def _locor_sample_mapping(sample, role, use_masks):
    """wrap one xyz image and optionally its registration-validity mask."""
    mask = None
    if use_masks:
        mask = sample[f"{role}_mask"]
        assert mask is not None, f"LoCoR {role} mask is required when use_masks=true"
        mask = mask.detach().cpu().bool()
    return tensor_to_mapping(
        image=sample[role].detach().cpu().float(),
        mask=mask,
        spacing_xyz=sample["spacing_xyz"],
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


def _initialize_metric_registration_stage(
    initial_deformations,
    reference,
    moving,
    parameters,
    metric,
    device,
):
    """initialize a locor stage while the metric prepares its images."""
    registration_inputs = []
    for initial_deformation in initial_deformations:
        inverse = initial_deformation.inverse
        reference_parameters = (
            parameters.moving_image_parameters
            if inverse
            else parameters.reference_image_parameters
        )
        reference_stage = (moving if inverse else reference).cast(device=device)
        moving_stage = (reference if inverse else moving).cast(device=device)
        deformation_coordinates = reference.coordinate_system.cast(device=device)
        sampling_spacing = torch.as_tensor(
            reference_parameters.image_sampling_spacing,
            dtype=reference_stage.dtype,
        )
        reference_stage = metric.preprocess_stage(
            reference_stage,
            role="fixed",
            sampling_spacing=sampling_spacing,
            smoothing_truncate=reference_parameters.smoothing_truncate,
        )
        moving_stage = metric.preprocess_stage(
            moving_stage,
            role="moving",
            sampling_spacing=sampling_spacing,
            smoothing_truncate=reference_parameters.smoothing_truncate,
        )
        deformation_to_moving, _ = initial_deformation.build_full_deformation(
            deformation_coordinates
        )
        registered_moving = moving_stage @ deformation_to_moving
        moving_stage = _restrict_moving_to_masked_region(moving_stage)
        reference_stage = _resample_reference(
            reference_stage,
            registered_moving,
            reference_parameters,
        )
        registration_inputs.append((reference_stage, moving_stage))
    return registration_inputs


class LocorSolver(RegistrationSolver):
    name = "locor"

    def __init__(self, registration_cfg, device):
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)

    def register(self, metric, sample, sample_dir):
        device = self.device
        use_masks = self.registration_cfg.solver.use_masks
        reference = _locor_sample_mapping(
            sample,
            role="fixed",
            use_masks=use_masks,
        )
        moving = _locor_sample_mapping(
            sample,
            role="moving",
            use_masks=use_masks,
        )
        parameters = _build_parameters(
            solver_cfg=self.registration_cfg.solver,
            reference=reference,
            moving=moving,
        )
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
            mean_patch_count,
        ) = register_locor(
            reference=reference,
            moving=moving,
            parameters=parameters,
            metric=metric,
            bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
            debug_steps=debug_steps,
            devices=[device],
            sample_dir=sample_dir,
        )
        moving = moving.cast(device=deformation_to_moving.device).modify_sampler(
            LinearInterpolator(extrapolation_mode="zeros")
        )
        registered = (moving @ deformation_to_moving).resample_to(
            reference.coordinate_system.cast(device=deformation_to_moving.device)
        )
        registered_values = registered.sample().generate_values()
        warped_moving = registered_values.detach().cpu().float()

        displacement = deformation_to_moving.sample(
            data_format=DataFormat.voxel_displacements()
        ).generate_values()
        solution = {
            "affine": sample["initial_affine"].clone(),
            "displacement": displacement[0].detach().cpu().contiguous().float(),
            "warped_moving": warped_moving,
            "history": history,
            "debug_warped": debug_warped,
            "mean_original_resolution_patch_count": mean_patch_count,
        }
        return solution


def register_locor(
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    parameters: RegistrationParameters,
    metric: RegistrationMetric,
    bidirectional_for_symmetric_metrics: bool,
    debug_steps: set[int],
    devices: Sequence[torch_device] | None = None,
    sample_dir=None,
) -> tuple[
    tuple[GridComposableMapping, GridComposableMapping],
    list[dict],
    list[dict],
    float,
]:
    """run the locor registration pipeline with a pluggable similarity metric."""
    if devices is None or not devices:
        devices = [reference.device]
    assert len(devices) == 1, "split LoCoR registration currently supports one device"
    history: list[dict] = []
    debug_warped: list[dict] = []
    deformations, mean_patch_count = _register(
        rank=None,
        reference=reference,
        moving=moving,
        parameters=parameters,
        metric=metric,
        bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
        device=devices[0],
        history=history,
        debug_steps=debug_steps,
        debug_warped=debug_warped,
        sample_dir=sample_dir,
    )
    return tuple(deformations), history, debug_warped, mean_patch_count


def _register(
    rank: int | None,
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    parameters: RegistrationParameters,
    metric: RegistrationMetric,
    bidirectional_for_symmetric_metrics: bool,
    device: torch_device,
    history: list[dict],
    debug_steps: set[int],
    debug_warped: list[dict],
    sample_dir,
):
    if device.type == "cuda":
        set_cuda_device(device)
    process_rank_postfix = "" if rank is None else f" (process {rank})"

    initialization_parameters = (
        parameters.affine_stage_parameters
        if parameters.affine_stage_parameters is not None
        else parameters.dense_stage_parameters[0]
    )
    initialization_image_parameters = (
        initialization_parameters.reference_image_parameters
    )
    initialization_sampling_spacing = torch.as_tensor(
        initialization_image_parameters.image_sampling_spacing,
        dtype=reference.dtype,
    )
    initialization_reference = metric.preprocess_stage(
        reference.cast(device=device),
        role="fixed",
        sampling_spacing=initialization_sampling_spacing,
        smoothing_truncate=initialization_image_parameters.smoothing_truncate,
    )
    initialization_moving = metric.preprocess_stage(
        moving.cast(device=device),
        role="moving",
        sampling_spacing=initialization_sampling_spacing,
        smoothing_truncate=initialization_image_parameters.smoothing_truncate,
    )
    metric.initialize(
        fixed=initialization_reference,
        moving=initialization_moving,
        trainable=True,
    )

    deformations: list[SymmetricDeformationModel] = []
    original_resolution_patch_counts = []
    full_deformation_references: list[CoordinateSystem] = []
    if rank in (0, None):
        deformations.append(SymmetricDeformationModel())
        full_deformation_references.append(reference.coordinate_system.cast(device=device))
    if rank in (1, None):
        deformations.append(SymmetricDeformationModel(inverse=True))
        full_deformation_references.append(moving.coordinate_system.cast(device=device))

    if parameters.affine_stage_parameters is not None:
        print(f"Starting affine stage{process_rank_postfix}")
        deformations, original_resolution_patch_counts = _register_affine(
            initial_deformations=deformations,
            reference=reference,
            moving=moving,
            parameters=parameters.affine_stage_parameters,
            metric=metric,
            bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
            device=device,
            rank=rank,
            history=history,
            debug_steps=debug_steps,
            debug_warped=debug_warped,
            sample_dir=sample_dir,
            stage_name="affine",
        )

    for index, dense_stage_parameters in enumerate(parameters.dense_stage_parameters):
        print(f"Starting dense stage {index + 1}{process_rank_postfix}")
        deformations, original_resolution_patch_counts = _register_dense(
            initial_deformations=deformations,
            reference=reference,
            moving=moving,
            parameters=dense_stage_parameters,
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
    deformation_coordinates = reference.coordinate_system.cast(device=device)
    for deformation, full_deformation_reference in zip(
        deformations,
        full_deformation_references,
    ):
        full_deformation, _ = deformation.build_full_deformation(deformation_coordinates)
        output_deformations.append(
            full_deformation.assign_coordinates(full_deformation_reference)
        )
    assert len(original_resolution_patch_counts) > 0, (
        "LoCoR registration needs metric calls in its final stage"
    )
    mean_patch_count = sum(original_resolution_patch_counts) / len(
        original_resolution_patch_counts
    )
    return output_deformations, mean_patch_count


def _register_affine(
    initial_deformations: Sequence[SymmetricDeformationModel],
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    parameters: AffineStageParameters,
    metric: RegistrationMetric,
    bidirectional_for_symmetric_metrics: bool,
    device: torch_device,
    rank: int | None,
    history: list[dict],
    debug_steps: set[int],
    debug_warped: list[dict],
    sample_dir,
    stage_name: str,
) -> tuple[list[SymmetricDeformationModel], list[float]]:
    affine_parameters = AffineTransformationParameters(
        n_dims=len(reference.coordinate_system.spatial_shape),
        transformation_type=parameters.transformation_type,
    )
    affine_parameters.to(device=device, dtype=reference.dtype)
    optimizer = Adam(
        affine_parameters.parameters(),
        lr=parameters.transformation_learning_rate,
    )
    metric_optimizers = metric.optimizers()
    registration_inputs = _initialize_metric_registration_stage(
        initial_deformations=initial_deformations,
        reference=reference,
        moving=moving,
        parameters=parameters,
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
        direction_index: metric_stage_visualization_dir(
            sample_dir=sample_dir,
            stage_name=stage_name,
            direction_index=(
                direction_index if len(direction_items) > 1 else None
            ),
        )
        for direction_index, _ in direction_items
    }
    for direction_index, (
        (reference_initialized, _),
        _,
    ) in direction_items:
        metric.init_fixed(reference_initialized, cache_key=direction_index)
    normalizing_affine, inverse_normalizing_affine = _normalizing_affine(
        moving.coordinate_system.cast(device=device)
    )
    process_rank_postfix = "" if rank is None else f" (process {rank})"
    progress_bar = tqdm(range(parameters.n_iterations), position=rank)
    patch_counts = []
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
                    (reference_initialized, moving_initialized),
                    initial_deformation,
                ) = direction_item
                updated_deformation = initial_deformation.set_affine(
                    affine_parameters=affine_parameters(),
                    affine_transformation_type=parameters.transformation_type,
                    normalizing_affine=normalizing_affine,
                    normalizing_affine_inverse=inverse_normalizing_affine,
                )
                registered_moving = (
                    moving_initialized @ updated_deformation.affine
                ).resample_to(reference_initialized)
                similarity_loss, patch_count = metric.loss_and_backward(
                    fixed=reference_initialized,
                    warped_moving=registered_moving,
                    cache_key=direction_index,
                    weight=1.0 / n_directions,
                    retain_graph=direction_position < n_directions - 1,
                    visualization_dir=(
                        visualization_dirs[direction_index]
                        if stage_step == 0
                        else None
                    ),
                )
                similarity_losses.append(similarity_loss)
                patch_counts.append(patch_count)
            loss = stack(similarity_losses).mean()
            optimizer.step()
            for metric_optimizer in metric_optimizers:
                metric_optimizer.step()
            history.append(
                {
                    "step": len(history),
                    "stage": "affine",
                    "stage_step": int(stage_step),
                    "loss": float(loss.detach().cpu()),
                }
            )
            debug_deformation = None
            if history[-1]["step"] in debug_steps:
                assert debug_initial_deformation is not None, (
                    "LoCoR debug snapshots require the forward deformation"
                )
                debug_deformation = debug_initial_deformation.set_affine(
                    affine_parameters=(
                        affine_parameters.transformation_parameters.data
                    ),
                    affine_transformation_type=parameters.transformation_type,
                    normalizing_affine=normalizing_affine,
                    normalizing_affine_inverse=inverse_normalizing_affine,
                )
            _append_debug_warped(
                debug_warped=debug_warped,
                debug_steps=debug_steps,
                step=history[-1]["step"],
                deformation=debug_deformation,
                reference=reference,
                moving=moving,
                device=device,
            )
            progress_bar.set_description(f"Loss{process_rank_postfix}: {loss.item():.4e}")
    clear_sampling_cache()
    deformations = [
        initial_deformation.set_affine(
            affine_parameters=affine_parameters.transformation_parameters.data,
            affine_transformation_type=parameters.transformation_type,
            normalizing_affine=normalizing_affine,
            normalizing_affine_inverse=inverse_normalizing_affine,
        )
        for initial_deformation in initial_deformations
    ]
    return deformations, patch_counts


def _register_dense(
    initial_deformations: Sequence[SymmetricDeformationModel],
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    parameters: DenseStageParameters,
    metric: RegistrationMetric,
    bidirectional_for_symmetric_metrics: bool,
    device: torch_device,
    rank: int | None,
    history: list[dict],
    debug_steps: set[int],
    debug_warped: list[dict],
    stage_name: str,
    sample_dir,
) -> tuple[list[SymmetricDeformationModel], list[float]]:
    deformation_coordinates = reference.coordinate_system.cast(device=device)
    deformation_sampling_coordinates = deformation_coordinates.reformat(
        voxel_size=parameters.deformation_sampling_spacing,
        reference=Center(),
        spatial_shape=OriginalFOV(fitting_method="ceil"),
    )
    spline_svf_coordinates = deformation_coordinates.reformat(
        voxel_size=parameters.spline_grid_spacing,
        reference=Center(),
        spatial_shape=OriginalFOV(fitting_method="ceil") + 1,
    )
    spline_parameters: Module = SplineParameters(
        n_dims=len(reference.coordinate_system.spatial_shape),
        spatial_shape=spline_svf_coordinates.spatial_shape,
    )
    spline_parameters.to(device=device, dtype=reference.dtype)
    optimizer = Adam(
        spline_parameters.parameters(),
        lr=parameters.deformation_learning_rate,
    )
    metric_optimizers = metric.optimizers()
    registration_inputs = _initialize_metric_registration_stage(
        initial_deformations=initial_deformations,
        reference=reference,
        moving=moving,
        parameters=parameters,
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
        direction_index: metric_stage_visualization_dir(
            sample_dir=sample_dir,
            stage_name=stage_name,
            direction_index=(
                direction_index if len(direction_items) > 1 else None
            ),
        )
        for direction_index, _ in direction_items
    }
    for direction_index, (
        (reference_initialized, _),
        _,
    ) in direction_items:
        metric.init_fixed(reference_initialized, cache_key=direction_index)
    process_rank_postfix = "" if rank is None else f" (process {rank})"
    progress_bar = tqdm(range(parameters.n_iterations), position=rank)
    patch_counts = []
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
                coordinate_system=spline_svf_coordinates,
                data_format=DataFormat.voxel_displacements(),
                sampler=CubicSplineSampler(mask_extrapolated_regions=False),
            ).resample_to(
                deformation_sampling_coordinates,
            )
            similarity_losses = []
            regularization_losses = []
            n_directions = len(direction_items)
            for direction_index, (
                (reference_initialized, moving_initialized),
                initial_deformation,
            ) in reversed(direction_items):
                reference_regularization_parameters = (
                    parameters.reference_regularization_parameters,
                    parameters.moving_regularization_parameters,
                )[initial_deformation.inverse]
                updated_deformation = initial_deformation.update(
                    update_svf=update_svf,
                    n_scalings_and_squarings=parameters.n_scalings_and_squarings,
                )
                deformation_to_moving, deformation_to_moving_without_affine = (
                    updated_deformation.build_full_deformation(
                        deformation_sampling_coordinates
                    )
                )
                registered_moving = (
                    moving_initialized @ deformation_to_moving
                ).resample_to(reference_initialized)
                similarity, patch_count = metric.loss_and_backward(
                    fixed=reference_initialized,
                    warped_moving=registered_moving,
                    cache_key=direction_index,
                    weight=1.0 / n_directions,
                    retain_graph=True,
                    visualization_dir=(
                        visualization_dirs[direction_index]
                        if stage_step == 0
                        else None
                    ),
                )
                patch_counts.append(patch_count)

                if reference_regularization_parameters is not None:
                    regularity = (
                        reference_regularization_parameters.weight
                        * reference_regularization_parameters.loss(
                            deformation_to_moving_without_affine
                        ).mean()
                    )
                else:
                    regularity = tensor(0.0, device=device, dtype=similarity.dtype)

                similarity_losses.append(similarity)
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
                    "LoCoR debug snapshots require the forward deformation"
                )
                debug_update_svf = samplable_volume(
                    spline_parameters.transformation_parameters.data,
                    coordinate_system=spline_svf_coordinates,
                    data_format=DataFormat.voxel_displacements(),
                    sampler=CubicSplineSampler(mask_extrapolated_regions=False),
                ).resample_to(
                    deformation_sampling_coordinates,
                )
                debug_deformation = debug_initial_deformation.update(
                    update_svf=debug_update_svf,
                    n_scalings_and_squarings=parameters.n_scalings_and_squarings,
                )
            _append_debug_warped(
                debug_warped=debug_warped,
                debug_steps=debug_steps,
                step=history[-1]["step"],
                deformation=debug_deformation,
                reference=reference,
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
        coordinate_system=spline_svf_coordinates,
        data_format=DataFormat.voxel_displacements(),
        sampler=CubicSplineSampler(mask_extrapolated_regions=False),
    ).resample_to(
        deformation_coordinates,
    )
    clear_sampling_cache()
    deformations = [
        initial_deformation.update(
            update_svf=final_update_svf,
            n_scalings_and_squarings=parameters.n_scalings_and_squarings,
        ).resample(deformation_coordinates)
        for initial_deformation in initial_deformations
    ]
    return deformations, patch_counts


def _append_debug_warped(
    debug_warped,
    debug_steps,
    step,
    deformation,
    reference,
    moving,
    device,
):
    if step not in debug_steps:
        return
    assert deformation is not None, (
        "LoCoR debug snapshot needs reference-direction deformation model"
    )
    reference_coordinates = reference.coordinate_system.cast(device=device)
    moving = moving.cast(device=device)
    deformation_to_moving, _ = deformation.build_full_deformation(
        reference_coordinates
    )
    registered_moving = (moving @ deformation_to_moving).resample_to(
        reference_coordinates
    )
    values = registered_moving.sample().generate_values()
    displacement = deformation_to_moving.sample(
        data_format=DataFormat.voxel_displacements()
    ).generate_values()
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


def _build_parameters(solver_cfg, reference, moving):
    learning_rate_multiplier = float(solver_cfg.learning_rate_multiplier)
    base_dense_learning_rate = float(solver_cfg.base_dense_learning_rate)
    reference_spacing = reference.coordinate_system.grid_spacing_cpu()
    moving_spacing = moving.coordinate_system.grid_spacing_cpu()
    affine_stage = None
    if solver_cfg.affine.enabled:
        affine_stage = AffineStageParameters(
            n_iterations=int(solver_cfg.affine.n_iterations),
            feature_learning_rate=0.0,
            transformation_learning_rate=(
                learning_rate_multiplier
                * float(solver_cfg.affine.transformation_learning_rate)
            ),
            reference_image_parameters=_image_parameters(
                spacing=reference_spacing,
                solver_cfg=solver_cfg,
                stage_cfg=solver_cfg.affine,
            ),
            moving_image_parameters=_image_parameters(
                spacing=moving_spacing,
                solver_cfg=solver_cfg,
                stage_cfg=solver_cfg.affine,
            ),
            transformation_type=AffineTransformationTypeDefinition.full(),
        )

    dense_stages = []
    min_reference_spacing = reference_spacing.amin().item()
    for dense_cfg in solver_cfg.dense_stages:
        dense_stages.append(
            DenseStageParameters(
                n_iterations=int(dense_cfg.n_iterations),
                feature_learning_rate=0.0,
                deformation_learning_rate=(
                    learning_rate_multiplier
                    * base_dense_learning_rate
                    * float(dense_cfg.deformation_learning_rate_multiplier)
                ),
                deformation_sampling_spacing=(
                    float(dense_cfg.deformation_sampling_spacing_multiplier)
                    * reference_spacing
                ),
                spline_grid_spacing=(
                    float(dense_cfg.spline_grid_spacing_multiplier) * reference_spacing
                ),
                reference_image_parameters=_image_parameters(
                    spacing=reference_spacing,
                    solver_cfg=solver_cfg,
                    stage_cfg=dense_cfg,
                ),
                moving_image_parameters=_image_parameters(
                    spacing=moving_spacing,
                    solver_cfg=solver_cfg,
                    stage_cfg=dense_cfg,
                ),
                reference_regularization_parameters=RegularizationParameters(
                    weight=(
                        float(solver_cfg.regularization_base_weight)
                        * (
                            float(dense_cfg.image_sampling_spacing_multiplier)
                            * min_reference_spacing
                        )
                        ** 2
                    ),
                    loss=BendingEnergy(),
                ),
                moving_regularization_parameters=None,
            )
        )

    return RegistrationParameters(
        feature_extraction_parameters_reference=None,
        feature_extraction_parameters_moving=None,
        affine_stage_parameters=affine_stage,
        dense_stage_parameters=dense_stages,
    )


def _image_parameters(spacing, solver_cfg, stage_cfg):
    sampling_spacing = float(stage_cfg.image_sampling_spacing_multiplier) * spacing
    return _StageImageParameters(
        image_sampling_spacing=sampling_spacing,
        sampling_coordinates_padding=stage_cfg.sampling_coordinates_padding,
        smoothing_truncate=float(solver_cfg.image_smoothing_truncate),
    )
