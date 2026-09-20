# source: https://hub.docker.com/r/honkamj/locor_remind2reg25 (2025-08-31), locor/registration.py
# Changed submission definitions retained verbatim; identical definitions imported from parent.
"""Registration functions"""

from ..registration import _normalizing_affine, _resample_reference, _restrict_moving_to_masked_region, _similarity_sampler, _similarity_sampling_coordinates, _tensor

from os import environ
from typing import Any, Sequence

from composable_mapping import (
    Affine,
    Center,
    CoordinateSystem,
    CubicSplineSampler,
    DataFormat,
    GridComposableMapping,
    LimitDirection,
    LinearInterpolator,
    OriginalFOV,
    OriginalShape,
    SamplableVolume,
    clear_sampling_cache,
    no_sampling_cache,
    samplable_volume,
    sampling_cache,
    stack_mappable_tensors,
)
from composable_mapping.util import combine_optional_masks
from torch import Tensor, cat
from torch import device as torch_device
from torch import dtype as torch_dtype
from torch import float32, rand, stack, tensor, zeros
from torch.cuda import set_device as set_cuda_device
from torch.distributed import init_process_group
from torch.multiprocessing import Pool, set_start_method
from torch.nn import Module
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Adam
from tqdm import tqdm  # type: ignore

from ..bounding_box import optimal_coordinates
from .config_parameters import (
    AffineStageParameters,
    DenseStageParameters,
    ImageParameters,
    PreprocessingParameters,
    RegistrationParameters,
)
from .feature_extractor import FeatureExtractor
from ..gaussian_sampler import GaussianSampler
from ..local_least_squares_error import local_least_squares_error
from ..symmetric_deformation_model import SymmetricDeformationModel
from ..transformation_modules import AffineTransformationParameters, SplineParameters


def register(
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    parameters: RegistrationParameters,
    reference_feature_extractor_state_dict: Any | None = None,
    moving_feature_extractor_state_dict: Any | None = None,
    devices: Sequence[torch_device] | None = None,
) -> tuple[GridComposableMapping, GridComposableMapping]:
    """Register the images and return the coordinate mappings in both directions.

    Coordinate mapping is returned in both directions but the non-affine
    component is learned in the coordinates of the reference image.
    """
    if devices is None or not devices:
        devices = [reference.device]
    if len(devices) == 1:
        return tuple(
            _register(
                None,
                reference,
                moving,
                parameters,
                reference_feature_extractor_state_dict,
                moving_feature_extractor_state_dict,
                device=devices[0],
            )
        )
    if len(devices) == 2:
        set_start_method("spawn")
        with Pool(2) as pool:
            return tuple(
                pool.starmap(
                    _register,
                    [
                        (
                            0,
                            reference,
                            moving,
                            parameters,
                            reference_feature_extractor_state_dict,
                            moving_feature_extractor_state_dict,
                            devices[0],
                        ),
                        (
                            1,
                            reference,
                            moving,
                            parameters,
                            reference_feature_extractor_state_dict,
                            moving_feature_extractor_state_dict,
                            devices[1],
                        ),
                    ],
                )
            )

    raise NotImplementedError(
        "Distributed registration is not implemented for more than two devices."
    )


def _register(
    rank: int | None,
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    parameters: RegistrationParameters,
    reference_feature_extractor_state_dict: Any | None,
    moving_feature_extractor_state_dict: Any | None,
    device: torch_device,
) -> Any:
    if device.type == "cuda":
        set_cuda_device(device)
    if rank is not None:
        environ.setdefault("MASTER_ADDR", "127.0.0.1")
        environ.setdefault("MASTER_PORT", "29500")
        init_process_group(backend="gloo", rank=rank, world_size=2)
        process_rank_postfix = f" (process {rank})"
    else:
        process_rank_postfix = ""

    if parameters.min_max_normalize:
        reference = _normalize(reference)
        moving = _normalize(moving)

    n_reference_channels = (
        1
        if parameters.reference_preprocessing_parameters[0].channels_as_batch_dimensions
        else reference.sample().channels_shape[0]
    )
    n_moving_channels = (
        1
        if parameters.moving_preprocessing_parameters[0].channels_as_batch_dimensions
        else moving.sample().channels_shape[0]
    )

    n_dims = len(reference.coordinate_system.spatial_shape)

    feature_extractors: list[FeatureExtractor | None] = []
    deformations: list[SymmetricDeformationModel] = []
    full_deformation_references: list[CoordinateSystem] = []
    if rank in (0, None):
        feature_extractors.append(
            None
            if parameters.feature_extraction_parameters_moving is None
            else FeatureExtractor(
                n_dims=n_dims,
                n_input_channels=(
                    n_moving_channels + n_moving_channels
                    if parameters.moving_preprocessing_parameters[
                        0
                    ].augment_with_derivative_magnitude  # pylint: disable=line-too-long
                    else n_moving_channels
                ),
                n_hidden_features=(
                    parameters.feature_extraction_parameters_moving.n_hidden_features
                ),
                n_output_channels=parameters.feature_extraction_parameters_moving.n_features,
                use_derivative_magnitude=parameters.feature_extraction_parameters_moving.use_derivative_magnitude,  # pylint: disable=line-too-long
                n_groups=parameters.feature_extraction_parameters_moving.n_groups,
            ).to(device=device, dtype=reference.dtype)
        )
        if moving_feature_extractor_state_dict is not None and feature_extractors[-1] is not None:
            print("Using pretrained moving feature extractor.")
            feature_extractors[-1].load_state_dict(moving_feature_extractor_state_dict)
        deformations.append(SymmetricDeformationModel())
        full_deformation_references.append(reference.coordinate_system.cast(device=device))
    if rank in (1, None):
        feature_extractors.append(
            None
            if parameters.feature_extraction_parameters_reference is None
            else FeatureExtractor(
                n_dims=n_dims,
                n_input_channels=(
                    n_reference_channels + n_reference_channels
                    if parameters.reference_preprocessing_parameters[
                        0
                    ].augment_with_derivative_magnitude  # pylint: disable=line-too-long
                    else n_reference_channels
                ),
                n_hidden_features=parameters.feature_extraction_parameters_reference.n_hidden_features,  # pylint: disable=line-too-long
                n_output_channels=parameters.feature_extraction_parameters_reference.n_features,
                use_derivative_magnitude=parameters.feature_extraction_parameters_reference.use_derivative_magnitude,  # pylint: disable=line-too-long
                n_groups=parameters.feature_extraction_parameters_reference.n_groups,
            ).to(device=device, dtype=moving.dtype)
        )
        if (
            reference_feature_extractor_state_dict is not None
            and feature_extractors[-1] is not None
        ):
            print("Using pretrained reference feature extractor.")
            feature_extractors[-1].load_state_dict(reference_feature_extractor_state_dict)
        deformations.append(SymmetricDeformationModel(inverse=True))
        full_deformation_references.append(moving.coordinate_system.cast(device=device))

    if parameters.affine_stage_parameters is not None:
        print(f"Starting affine stage{process_rank_postfix}")
        deformations = _register_affine(
            initial_deformations=deformations,
            feature_extractors=feature_extractors,
            reference=reference,
            moving=moving,
            parameters=parameters.affine_stage_parameters,
            device=device,
            rank=rank,
            preprocessing_parameters_reference=parameters.reference_preprocessing_parameters,
            preprocessing_parameters_moving=parameters.moving_preprocessing_parameters,
        )

    for index, dense_stage_parameters in enumerate(parameters.dense_stage_parameters):
        print(f"Starting dense stage {index + 1}{process_rank_postfix}")
        deformations = _register_dense(
            initial_deformations=deformations,
            feature_extractors=feature_extractors,
            reference=reference,
            moving=moving,
            parameters=dense_stage_parameters,
            device=device,
            rank=rank,
            preprocessing_parameters_reference=parameters.reference_preprocessing_parameters,
            preprocessing_parameters_moving=parameters.moving_preprocessing_parameters,
        )

    output_deformations: list[GridComposableMapping] = []
    deformation_coordinates = reference.coordinate_system.cast(device=device)
    for deformation, full_deformation_reference in zip(deformations, full_deformation_references):
        full_deformation, _ = deformation.build_full_deformation(deformation_coordinates)
        output_deformations.append(full_deformation.assign_coordinates(full_deformation_reference))

    if rank is not None:
        assert len(output_deformations) == 1
        return output_deformations[0]

    return output_deformations


def _register_affine(
    initial_deformations: Sequence[SymmetricDeformationModel],
    feature_extractors: Sequence[FeatureExtractor | None],
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    parameters: AffineStageParameters,
    device: torch_device,
    rank: int | None,
    preprocessing_parameters_reference: tuple[PreprocessingParameters, PreprocessingParameters],
    preprocessing_parameters_moving: tuple[PreprocessingParameters, PreprocessingParameters],
) -> list[SymmetricDeformationModel]:
    affine_parameters = AffineTransformationParameters(
        n_dims=len(reference.coordinate_system.spatial_shape),
        transformation_type=parameters.transformation_type,
    )
    affine_parameters.to(device=device, dtype=reference.dtype)
    if rank is not None:
        affine_parameters_distributed: Module = DistributedDataParallel(affine_parameters)
        process_rank_postfix = f" (process {rank})"
    else:
        affine_parameters_distributed = affine_parameters
        process_rank_postfix = ""
    optimizer = Adam(
        affine_parameters.parameters(),
        lr=parameters.transformation_learning_rate,
    )
    feature_optimizers: list[Adam] = []
    for feature_extractor in feature_extractors:
        if feature_extractor is not None:
            feature_optimizers.append(
                Adam(
                    feature_extractor.parameters(),
                    lr=parameters.feature_learning_rate,
                )
            )
    registration_inputs = _initialize_registration_stage(
        initial_deformations=initial_deformations,
        reference=reference,
        moving=moving,
        parameters=parameters,
        device=device,
        preprocessing_parameters_reference=preprocessing_parameters_reference,
        preprocessing_parameters_moving=preprocessing_parameters_moving,
    )
    normalizing_affine, inverse_normalizing_affine = _normalizing_affine(
        moving.coordinate_system.cast(device=device)
    )
    progress_bar = tqdm(range(parameters.n_iterations), position=rank)
    for _ in progress_bar:
        with sampling_cache():
            optimizer.zero_grad()
            for feature_optimizer in feature_optimizers:
                feature_optimizer.zero_grad()
            similarity_losses = []
            for (
                registration_input,
                feature_extractor,
                initial_deformation,
            ) in zip(registration_inputs, feature_extractors, initial_deformations):
                reference_image_parameters = (
                    parameters.reference_image_parameters,
                    parameters.moving_image_parameters,
                )[initial_deformation.inverse]
                if (
                    registration_input is not None
                    and feature_extractor is not None
                    and reference_image_parameters is not None
                ):
                    updated_deformation = initial_deformation.set_affine(
                        affine_parameters=affine_parameters_distributed(),
                        affine_transformation_type=parameters.transformation_type,
                        normalizing_affine=normalizing_affine,
                        normalizing_affine_inverse=inverse_normalizing_affine,
                    )
                    (reference_initialized, moving_initialized, similarity_coordinates) = (
                        registration_input
                    )
                    registered_moving = (
                        moving_initialized @ updated_deformation.affine
                    ).resample_to(reference_initialized)
                    features_moving = feature_extractor(registered_moving.sample())
                    similarity_sampler = _similarity_sampler(
                        reference_initialized,
                        reference_image_parameters,
                    )
                    # We disable the cache since the similarity sampler differs per iteration.
                    with no_sampling_cache():
                        similarity_losses.append(
                            local_least_squares_error(
                                SamplableVolume(
                                    features_moving,
                                    coordinate_system=reference_initialized.coordinate_system,
                                ),
                                reference_initialized,
                                sampler=similarity_sampler,
                                coordinates=similarity_coordinates,
                                regularization=reference_image_parameters.matrix_solve_epsilon,
                                eps=reference_image_parameters.similarity_logarithm_epsilon,
                            ).mean()
                        )
            if similarity_losses:
                loss = stack(similarity_losses).sum() / len(initial_deformations)
                loss.backward()
                optimizer.step()
                for feature_optimizer in feature_optimizers:
                    feature_optimizer.step()
                progress_bar.set_description(f"Loss{process_rank_postfix}: {loss.item():.4e}")
    clear_sampling_cache()
    return [
        initial_deformation.set_affine(
            affine_parameters=affine_parameters.transformation_parameters.data,
            affine_transformation_type=parameters.transformation_type,
            normalizing_affine=normalizing_affine,
            normalizing_affine_inverse=inverse_normalizing_affine,
        )
        for initial_deformation in initial_deformations
    ]


def _register_dense(
    initial_deformations: Sequence[SymmetricDeformationModel],
    feature_extractors: Sequence[FeatureExtractor | None],
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    parameters: DenseStageParameters,
    device: torch_device,
    rank: int | None,
    preprocessing_parameters_reference: tuple[PreprocessingParameters, PreprocessingParameters],
    preprocessing_parameters_moving: tuple[PreprocessingParameters, PreprocessingParameters],
) -> list[SymmetricDeformationModel]:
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
    if rank is not None:
        spline_parameters_distributed: Module = DistributedDataParallel(spline_parameters)
        process_rank_postfix = f" (process {rank})"
    else:
        spline_parameters_distributed = spline_parameters
        process_rank_postfix = ""
    optimizer = Adam(
        spline_parameters.parameters(),
        lr=parameters.deformation_learning_rate,
    )
    feature_optimizers: list[Adam] = []
    for feature_extractor in feature_extractors:
        if feature_extractor is not None:
            feature_optimizers.append(
                Adam(
                    feature_extractor.parameters(),
                    lr=parameters.feature_learning_rate,
                )
            )
    registration_inputs = _initialize_registration_stage(
        initial_deformations=initial_deformations,
        reference=reference,
        moving=moving,
        parameters=parameters,
        device=device,
        preprocessing_parameters_reference=preprocessing_parameters_reference,
        preprocessing_parameters_moving=preprocessing_parameters_moving,
    )
    progress_bar = tqdm(range(parameters.n_iterations), position=rank)
    for _ in progress_bar:
        with sampling_cache():
            optimizer.zero_grad()
            for feature_optimizer in feature_optimizers:
                feature_optimizer.zero_grad()
            update_svf = samplable_volume(
                spline_parameters_distributed(),
                coordinate_system=spline_svf_coordinates,
                data_format=DataFormat.voxel_displacements(),
                sampler=CubicSplineSampler(mask_extrapolated_regions=False),
            ).resample_to(
                deformation_sampling_coordinates,
            )
            similarity_losses = []
            regularization_losses = []
            for (
                registration_input,
                feature_extractor,
                initial_deformation,
            ) in reversed(list(zip(registration_inputs, feature_extractors, initial_deformations))):
                reference_regularization_parameters = (
                    parameters.reference_regularization_parameters,
                    parameters.moving_regularization_parameters,
                )[initial_deformation.inverse]
                if (
                    registration_input is not None and feature_extractor is not None
                ) or reference_regularization_parameters is not None:
                    updated_deformation = initial_deformation.update(
                        update_svf=update_svf,
                        n_scalings_and_squarings=parameters.n_scalings_and_squarings,
                    )
                    deformation_to_moving, deformation_to_moving_without_affine = (
                        updated_deformation.build_full_deformation(deformation_sampling_coordinates)
                    )
                    if reference_regularization_parameters is not None:
                        regularization_losses.append(
                            reference_regularization_parameters.weight
                            * reference_regularization_parameters.loss(
                                deformation_to_moving_without_affine
                            ).mean()
                        )
                    reference_image_parameters = (
                        parameters.reference_image_parameters,
                        parameters.moving_image_parameters,
                    )[initial_deformation.inverse]
                    if (
                        registration_input is not None
                        and feature_extractor is not None
                        and reference_image_parameters is not None
                    ):
                        (reference_initialized, moving_initialized, similarity_coordinates) = (
                            registration_input
                        )
                        registered_moving = (
                            moving_initialized @ deformation_to_moving
                        ).resample_to(reference_initialized)
                        features_moving = feature_extractor(registered_moving.sample())
                        similarity_sampler = _similarity_sampler(
                            reference_initialized,
                            reference_image_parameters,
                        )
                        # We disable the cache since the similarity sampler differs per iteration.
                        with no_sampling_cache():
                            similarity_losses.append(
                                local_least_squares_error(
                                    SamplableVolume(
                                        features_moving,
                                        coordinate_system=reference_initialized.coordinate_system,
                                    ),
                                    reference_initialized,
                                    sampler=similarity_sampler,
                                    coordinates=similarity_coordinates,
                                    regularization=reference_image_parameters.matrix_solve_epsilon,
                                    eps=reference_image_parameters.similarity_logarithm_epsilon,
                                ).mean()
                            )
            if similarity_losses or regularization_losses:
                mean_similarity_loss = (
                    stack(similarity_losses).sum() / len(initial_deformations)
                    if similarity_losses
                    else zeros(tuple(), device=device, dtype=reference.dtype)
                )
                mean_regularization_loss = (
                    stack(regularization_losses).sum() / len(initial_deformations)
                    if regularization_losses
                    else zeros(tuple(), device=device, dtype=reference.dtype)
                )
                loss = mean_similarity_loss + mean_regularization_loss

                loss.backward()
                optimizer.step()
                for feature_optimizer in feature_optimizers:
                    feature_optimizer.step()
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
    return [
        initial_deformation.update(
            update_svf=final_update_svf,
            n_scalings_and_squarings=parameters.n_scalings_and_squarings,
        ).resample(deformation_coordinates)
        for initial_deformation in initial_deformations
    ]


def _initialize_registration_stage(
    initial_deformations: Sequence[SymmetricDeformationModel],
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    parameters: AffineStageParameters | DenseStageParameters,
    device: torch_device,
    preprocessing_parameters_reference: tuple[PreprocessingParameters, PreprocessingParameters],
    preprocessing_parameters_moving: tuple[PreprocessingParameters, PreprocessingParameters],
) -> Sequence[tuple[GridComposableMapping, GridComposableMapping, CoordinateSystem] | None]:
    registration_inputs: list[
        tuple[GridComposableMapping, GridComposableMapping, CoordinateSystem] | None
    ] = []
    for initial_deformation in initial_deformations:
        reference_parameters = (
            parameters.reference_image_parameters
            if not initial_deformation.inverse
            else parameters.moving_image_parameters
        )
        if reference_parameters is None:
            registration_inputs.append(None)
        else:
            reference_initialized, moving_initialized = _initialize_image_pair(
                reference=reference if not initial_deformation.inverse else moving,
                moving=moving if not initial_deformation.inverse else reference,
                reference_parameters=reference_parameters,
                initial_deformation=initial_deformation,
                deformation_coordinates=reference.coordinate_system,
                device=device,
                preprocessing_parameters_reference=(
                    preprocessing_parameters_reference[1]
                    if not initial_deformation.inverse
                    else preprocessing_parameters_moving[1]
                ),
                preprocessing_parameters_moving=(
                    preprocessing_parameters_moving[0]
                    if not initial_deformation.inverse
                    else preprocessing_parameters_reference[0]
                ),
            )
            similarity_coordinates = _similarity_sampling_coordinates(
                reference_initialized,
                reference_parameters,
            )
            registration_inputs.append(
                (reference_initialized, moving_initialized, similarity_coordinates)
            )
    return registration_inputs


def _initialize_image_pair(
    reference: GridComposableMapping,
    moving: GridComposableMapping,
    reference_parameters: ImageParameters,
    initial_deformation: SymmetricDeformationModel,
    deformation_coordinates: CoordinateSystem,
    device: torch_device,
    preprocessing_parameters_reference: PreprocessingParameters,
    preprocessing_parameters_moving: PreprocessingParameters,
) -> tuple[GridComposableMapping, GridComposableMapping]:
    reference = reference.cast(device=device)
    moving = moving.cast(device=device)
    deformation_coordinates = deformation_coordinates.cast(device=device)

    reference_smoothed = _preprocess_mapping(
        reference,
        sampling_spacing=_tensor(reference_parameters.image_sampling_spacing, reference.dtype),
        truncate_at_n_stds=reference_parameters.truncate_image_smoothing_at_n_stds,
        preprocessing_parameters=preprocessing_parameters_reference,
    )
    moving_smoothed = _preprocess_mapping(
        moving,
        sampling_spacing=_tensor(reference_parameters.image_sampling_spacing, reference.dtype),
        truncate_at_n_stds=reference_parameters.truncate_image_smoothing_at_n_stds,
        preprocessing_parameters=preprocessing_parameters_moving,
    )

    deformation_to_moving, _ = initial_deformation.build_full_deformation(deformation_coordinates)
    registered_moving = moving_smoothed @ deformation_to_moving

    moving_smoothed = _restrict_moving_to_masked_region(moving_smoothed)
    reference_resampled = _resample_reference(
        reference_smoothed, registered_moving, reference_parameters
    )

    return reference_resampled, moving_smoothed


def _preprocess_mapping(
    image: GridComposableMapping,
    sampling_spacing: Tensor,
    truncate_at_n_stds: int | float,
    preprocessing_parameters: PreprocessingParameters,
) -> GridComposableMapping:
    if preprocessing_parameters.channels_as_batch_dimensions:
        image = _move_channels_to_batch_dims(image)
    voxel_size = image.coordinate_system.grid_spacing_cpu()
    smoothing_stds = 2.0 * sampling_spacing / voxel_size / 6.0
    smoothing_stds[sampling_spacing / voxel_size <= 1.0 + 1e-3] = 1e-6
    smoothing_sampler = GaussianSampler(
        truncate_at=[truncate_at_n_stds * std for std in smoothing_stds],
        std=smoothing_stds.tolist(),
    )
    sampled_image = image.sample()
    values, mask = sampled_image.generate(generate_missing_mask=False, cast_mask=False)
    if mask is not None:
        values = values * mask
    smoothed_values = (
        samplable_volume(
            values,
            coordinate_system=image.coordinate_system,
            sampler=smoothing_sampler,
        )
        .sample()
        .generate_values()
    )
    if mask is not None:
        smoothed_mask = (
            samplable_volume(
                mask.to(image.dtype),
                coordinate_system=image.coordinate_system,
                sampler=smoothing_sampler,
            )
            .sample()
            .generate_values()
        )
        smoothed_values = smoothed_values / (smoothed_mask + 1e-6)

    smoothed_image = samplable_volume(
        smoothed_values,
        coordinate_system=image.coordinate_system,
        mask=mask,
        sampler=LinearInterpolator(),
    )
    if not preprocessing_parameters.augment_with_derivative_magnitude:
        return smoothed_image
    coordinates = image.coordinate_system.reformat(
        reference=Center(),
        spatial_shape=OriginalShape() - 2,
    )
    derivatives = stack_mappable_tensors(
        *(
            smoothed_image.modify_sampler(
                sampler=LinearInterpolator(limit_direction=LimitDirection.average()).derivative(
                    spatial_dim=spatial_dim
                )
            ).sample_to(coordinates)
            for spatial_dim in range(len(smoothing_stds))
        ),
        channel_index=0,
    )
    derivative_values, derivative_mask = derivatives.generate()
    derivative_magnitude = derivative_values.norm(dim=1, keepdim=False)
    smoothed_values, smoothed_mask = smoothed_image.sample_to(coordinates).generate()
    joint_mapping = samplable_volume(
        cat([smoothed_values, derivative_magnitude], dim=1),
        coordinate_system=coordinates,
        mask=combine_optional_masks(
            smoothed_mask,
            derivative_mask[:, 0],
        ),
    )
    return joint_mapping


def _normalize(
    image: GridComposableMapping,
) -> SamplableVolume:
    values, mask = image.sample().generate(generate_missing_mask=False, cast_mask=False)
    if mask is None:
        image_min = float(values.amin())
        image_max = float(values.amax())
    else:
        valid_voxels = values[mask.broadcast_to(values.shape)]
        image_min = float(valid_voxels.amin())
        image_max = float(valid_voxels.amax())
    values = values.clamp(min=image_min, max=image_max)
    values = (values - image_min) / (image_max - image_min)
    return samplable_volume(
        values,
        mask=mask,
        coordinate_system=image.coordinate_system,
    )


def _move_channels_to_batch_dims(mapping: GridComposableMapping) -> GridComposableMapping:
    values, mask = mapping.sample().generate()
    values = values.view(-1, 1, *values.shape[2:])
    mapping = samplable_volume(
        values,
        mask=None if mask is None else mask.broadcast_to((values.shape[0], *mask.shape[1:])),
        coordinate_system=mapping.coordinate_system,
    )
    return mapping
