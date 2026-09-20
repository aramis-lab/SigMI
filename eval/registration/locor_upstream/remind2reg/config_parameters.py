# source: https://hub.docker.com/r/honkamj/locor_remind2reg25 (2025-08-31), locor/config_parameters.py
# Changed submission definitions retained verbatim; identical definitions imported from parent.
"""Configuration parameters for the image registration tool."""

from ..config_parameters import ConfigBuildingArguments, ImageParameters, RegularizationParameters

from dataclasses import dataclass
from typing import Callable, Sequence

from composable_mapping import GridComposableMapping, SamplableVolume
from torch import Tensor

from ..affine_transformation import AffineTransformationTypeDefinition


@dataclass
class AffineStageParameters:
    """Configuration parameters for the affine stage."""

    n_iterations: int
    feature_learning_rate: int | float
    transformation_learning_rate: int | float

    reference_image_parameters: ImageParameters | None
    moving_image_parameters: ImageParameters | None

    transformation_type: AffineTransformationTypeDefinition


@dataclass
class DenseStageParameters:
    """Configuration parameters for a single dense stage."""

    n_iterations: int
    feature_learning_rate: int | float
    deformation_learning_rate: int | float
    deformation_sampling_spacing: Sequence[int | float] | Tensor

    spline_grid_spacing: Sequence[int | float] | Tensor

    reference_image_parameters: ImageParameters | None
    moving_image_parameters: ImageParameters | None

    reference_regularization_parameters: RegularizationParameters | None
    moving_regularization_parameters: RegularizationParameters | None

    n_scalings_and_squarings: int = 6


@dataclass
class FeatureExtractionParameters:
    """Feature extraction parameters."""

    n_features: int
    n_hidden_features: Sequence[int]
    use_derivative_magnitude: bool
    n_groups: int = 1


@dataclass
class PreprocessingParameters:
    """Preprocessing parameters for the images before registration."""

    augment_with_derivative_magnitude: bool = True
    channels_as_batch_dimensions: bool = False


@dataclass
class RegistrationParameters:
    """Configuration parameters for the image registration tool."""

    feature_extraction_parameters_reference: FeatureExtractionParameters | None
    feature_extraction_parameters_moving: FeatureExtractionParameters | None

    affine_stage_parameters: AffineStageParameters | None
    dense_stage_parameters: Sequence[DenseStageParameters]

    reference_preprocessing_parameters: tuple[PreprocessingParameters, PreprocessingParameters]
    moving_preprocessing_parameters: tuple[PreprocessingParameters, PreprocessingParameters]

    min_max_normalize: bool = True


