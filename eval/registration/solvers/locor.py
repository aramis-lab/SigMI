from typing import Sequence

import torch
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
from torch import device as torch_device
from torch import stack, tensor
from torch.cuda import set_device as set_cuda_device
from torch.nn import Module
from torch.optim import Adam
from tqdm import tqdm

from eval.registration.locor_adapter import (
    landmarks_from_locor_displacement,
    locor_values_to_project_tensor,
    project_tensor_to_locor_values,
)
from eval.registration.metrics.interface import RegistrationMetric
from eval.registration.solvers.interface import RegistrationSolver
from eval.registration.locor_upstream.affine_transformation import (
    AffineTransformationTypeDefinition,
)
from eval.registration.locor_upstream.config_parameters import (
    AffineStageParameters,
    DenseStageParameters,
    FeatureExtractionParameters,
    ImageParameters,
    RegistrationParameters,
    RegularizationParameters,
)
from eval.registration.locor_upstream.registration import (
    _initialize_registration_stage,
    _normalizing_affine,
    _normalize,
)
from eval.registration.locor_upstream.regularization import BendingEnergy
from eval.registration.locor_upstream.symmetric_deformation_model import (
    SymmetricDeformationModel,
)
from eval.registration.locor_upstream.transformation_modules import (
    AffineTransformationParameters,
    SplineParameters,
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


class LocorSolver(RegistrationSolver):
    name = "locor"

    def __init__(self, registration_cfg, device):
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)

    def register(self, metric, sample, sample_dir):
        assert hasattr(metric, "initialize_registration_state"), "LoCoR solver needs metric hooks"
        assert hasattr(metric, "registration_stage_optimizers"), "LoCoR solver needs metric hooks"
        assert hasattr(metric, "sampled_masked_loss"), "LoCoR solver needs metric hooks"

        device = self.device
        reference = _tensor_to_locor_volume(
            tensor=sample["fixed"],
            spacing_xyz=sample["spacing_xyz"],
        )
        moving = _tensor_to_locor_volume(
            tensor=sample["moving"],
            spacing_xyz=sample["spacing_xyz"],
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
        )
        moving = moving.cast(device=deformation_to_moving.device).modify_sampler(
            LinearInterpolator(extrapolation_mode="zeros")
        )
        registered = (moving @ deformation_to_moving).resample_to(
            reference.coordinate_system.cast(device=deformation_to_moving.device)
        )
        registered_values = registered.sample().generate_values()
        warped_moving = _locor_values_to_tensor(registered_values)

        displacement = deformation_to_moving.sample(
            data_format=DataFormat.voxel_displacements()
        ).generate_values()
        estimated_landmarks = _landmarks_from_displacement(
            reference_landmarks=sample["reference_landmarks"],
            displacement=displacement,
        )
        solution = {
            "affine": sample["initial_affine"].clone(),
            "estimated_landmarks": estimated_landmarks,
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
):
    if device.type == "cuda":
        set_cuda_device(device)
    process_rank_postfix = "" if rank is None else f" (process {rank})"

    reference = _normalize(reference)
    moving = _normalize(moving)

    metric.initialize_registration_state(
        reference=reference,
        moving=moving,
        parameters=parameters,
        rank=rank,
        device=device,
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
    metric_optimizers = metric.registration_stage_optimizers(parameters)
    registration_inputs = _initialize_registration_stage(
        initial_deformations=initial_deformations,
        reference=reference,
        moving=moving,
        parameters=parameters,
        device=device,
    )
    direction_items = _active_direction_items(
        metric=metric,
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
    )
    for direction_index, (
        (reference_initialized, _, _),
        _,
    ) in direction_items:
        metric.init_fixed_from_mapping(
            direction_index=direction_index,
            reference_initialized=reference_initialized,
        )
    normalizing_affine, inverse_normalizing_affine = _normalizing_affine(
        moving.coordinate_system.cast(device=device)
    )
    process_rank_postfix = "" if rank is None else f" (process {rank})"
    progress_bar = tqdm(range(parameters.n_iterations), position=rank)
    patch_counts = []
    for stage_step in progress_bar:
        with sampling_cache():
            optimizer.zero_grad()
            for metric_optimizer in metric_optimizers:
                metric_optimizer.zero_grad()
            similarity_losses = []
            debug_registered_moving = None
            n_directions = len(direction_items)
            for direction_position, direction_item in enumerate(direction_items):
                direction_index, (
                    (
                        reference_initialized,
                        moving_initialized,
                        similarity_coordinates,
                    ),
                    initial_deformation,
                ) = direction_item
                reference_image_parameters = (
                    parameters.reference_image_parameters,
                    parameters.moving_image_parameters,
                )[initial_deformation.inverse]
                updated_deformation = initial_deformation.set_affine(
                    affine_parameters=affine_parameters(),
                    affine_transformation_type=parameters.transformation_type,
                    normalizing_affine=normalizing_affine,
                    normalizing_affine_inverse=inverse_normalizing_affine,
                )
                registered_moving = (
                    moving_initialized @ updated_deformation.affine
                ).resample_to(reference_initialized)
                if direction_index == 0:
                    debug_registered_moving = registered_moving
                similarity_loss, patch_count = metric.sampled_masked_loss_and_backward(
                    direction_index=direction_index,
                    reference_initialized=reference_initialized,
                    registered_moving=registered_moving,
                    reference_image_parameters=reference_image_parameters,
                    similarity_coordinates=similarity_coordinates,
                    weight=1.0 / n_directions,
                    retain_graph=direction_position < n_directions - 1,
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
            _append_debug_warped(
                debug_warped=debug_warped,
                debug_steps=debug_steps,
                step=history[-1]["step"],
                registered_moving=debug_registered_moving,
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
    metric_optimizers = metric.registration_stage_optimizers(parameters)
    registration_inputs = _initialize_registration_stage(
        initial_deformations=initial_deformations,
        reference=reference,
        moving=moving,
        parameters=parameters,
        device=device,
    )
    direction_items = _active_direction_items(
        metric=metric,
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=bidirectional_for_symmetric_metrics,
    )
    for direction_index, (
        (reference_initialized, _, _),
        _,
    ) in direction_items:
        metric.init_fixed_from_mapping(
            direction_index=direction_index,
            reference_initialized=reference_initialized,
        )
    process_rank_postfix = "" if rank is None else f" (process {rank})"
    progress_bar = tqdm(range(parameters.n_iterations), position=rank)
    patch_counts = []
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
            debug_registered_moving = None
            n_directions = len(direction_items)
            for direction_index, (
                (reference_initialized, moving_initialized, similarity_coordinates),
                initial_deformation,
            ) in reversed(direction_items):
                reference_image_parameters = (
                    parameters.reference_image_parameters,
                    parameters.moving_image_parameters,
                )[initial_deformation.inverse]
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
                if direction_index == 0:
                    debug_registered_moving = registered_moving
                similarity, patch_count = metric.sampled_masked_loss_and_backward(
                    direction_index=direction_index,
                    reference_initialized=reference_initialized,
                    registered_moving=registered_moving,
                    reference_image_parameters=reference_image_parameters,
                    similarity_coordinates=similarity_coordinates,
                    weight=1.0 / n_directions,
                    retain_graph=True,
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
            _append_debug_warped(
                debug_warped=debug_warped,
                debug_steps=debug_steps,
                step=history[-1]["step"],
                registered_moving=debug_registered_moving,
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


def _append_debug_warped(debug_warped, debug_steps, step, registered_moving):
    if step not in debug_steps:
        return
    assert registered_moving is not None, "LoCoR debug snapshot needs reference direction"
    values = registered_moving.sample().generate_values()
    debug_warped.append(
        {
            "step": int(step),
            "warped_moving": _locor_values_to_tensor(values),
        }
    )


def _tensor_to_locor_volume(tensor, spacing_xyz):
    assert tensor.ndim == 5, "LoCoR input tensors must be project-format (b,c,z,y,x)"
    assert tensor.shape[0] == 1 and tensor.shape[1] == 1, "LoCoR expects one 3d image"
    values = project_tensor_to_locor_values(tensor)
    coordinate_system = CoordinateSystem.voxel(
        spatial_shape=tuple(int(v) for v in values.shape[2:]),
        voxel_size=[float(v) for v in spacing_xyz],
        dtype=values.dtype,
        device=values.device,
    )
    return samplable_volume(
        values,
        coordinate_system=coordinate_system,
    )


def _locor_values_to_tensor(values):
    return locor_values_to_project_tensor(values)


def _landmarks_from_displacement(reference_landmarks, displacement):
    return landmarks_from_locor_displacement(reference_landmarks, displacement)


def _build_parameters(solver_cfg, reference, moving):
    learning_rate_multiplier = float(solver_cfg.learning_rate_multiplier)
    n_dims = len(reference.coordinate_system.spatial_shape)
    reference_spacing = reference.coordinate_system.grid_spacing_cpu()
    moving_spacing = moving.coordinate_system.grid_spacing_cpu()
    stride = [int(solver_cfg.similarity_sliding_window_stride)] * n_dims
    feature_parameters = FeatureExtractionParameters(
        n_features=int(solver_cfg.n_features),
        n_hidden_features=[int(v) for v in solver_cfg.n_hidden_features],
    )
    affine_stage = None
    if solver_cfg.affine.enabled:
        affine_stage = AffineStageParameters(
            n_iterations=int(solver_cfg.affine.n_iterations),
            feature_learning_rate=float(solver_cfg.feature_learning_rate),
            transformation_learning_rate=(
                learning_rate_multiplier
                * float(solver_cfg.affine.transformation_learning_rate)
            ),
            reference_image_parameters=_image_parameters(
                spacing=reference_spacing,
                common_cfg=solver_cfg,
                stage_cfg=solver_cfg.affine,
                stride=stride,
            ),
            moving_image_parameters=_image_parameters(
                spacing=moving_spacing,
                common_cfg=solver_cfg,
                stage_cfg=solver_cfg.affine,
                stride=stride,
            ),
            transformation_type=AffineTransformationTypeDefinition.full(),
        )

    dense_stages = []
    min_reference_spacing = reference_spacing.amin().item()
    for dense_cfg in solver_cfg.dense_stages:
        dense_stages.append(
            DenseStageParameters(
                n_iterations=int(dense_cfg.n_iterations),
                feature_learning_rate=float(solver_cfg.feature_learning_rate),
                deformation_learning_rate=(
                    learning_rate_multiplier
                    * float(dense_cfg.deformation_learning_rate)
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
                    common_cfg=solver_cfg,
                    stage_cfg=dense_cfg,
                    stride=stride,
                ),
                moving_image_parameters=_image_parameters(
                    spacing=moving_spacing,
                    common_cfg=solver_cfg,
                    stage_cfg=dense_cfg,
                    stride=stride,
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
        feature_extraction_parameters_reference=feature_parameters,
        feature_extraction_parameters_moving=feature_parameters,
        affine_stage_parameters=affine_stage,
        dense_stage_parameters=dense_stages,
    )


def _image_parameters(spacing, common_cfg, stage_cfg, stride):
    sampling_spacing = float(stage_cfg.image_sampling_spacing_multiplier) * spacing
    return ImageParameters(
        image_sampling_spacing=sampling_spacing,
        similarity_sliding_window_stride=stride,
        similarity_sliding_window_std=(
            sampling_spacing
            * float(common_cfg.similarity_sliding_window_std_multiplier)
        ),
        sampling_coordinates_padding=stage_cfg.sampling_coordinates_padding,
    )
