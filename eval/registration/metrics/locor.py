from math import prod
from typing import Sequence

from composable_mapping import (
    CoordinateSystem,
    GridComposableMapping,
    no_sampling_cache,
    samplable_volume,
)
from torch import device as torch_device
from torch.optim import Adam

from eval.registration.metrics.interface import RegistrationMetric, metric_channel_mode
from eval.registration.locor_upstream.config_parameters import (
    AffineStageParameters,
    DenseStageParameters,
    ImageParameters,
    RegistrationParameters,
)
from eval.registration.locor_upstream.feature_extractor import FeatureExtractor
from eval.registration.locor_upstream.local_least_squares_error import (
    local_least_squares_error,
)
from eval.registration.locor_upstream.registration import _similarity_sampler


class LocorMetric(RegistrationMetric):
    """learn the local basis functions used by the locor similarity.

    the registration loop owns the spatial transform; this metric owns the
    trainable feature extractors and computes the stage-local similarity loss.
    """

    name = "locor"
    is_symmetric = False

    def __init__(self, metric_cfg):
        self.metric_cfg = metric_cfg
        self.channel_mode = metric_channel_mode(metric_cfg)
        self.feature_extractors: list[FeatureExtractor] = []

    def loss(self, fixed, warped_moving):
        raise NotImplementedError(
            "The LoCoR local least-squares metric needs registration-time hooks; "
            "use eval/registration/solver=locor."
        )

    def initialize_registration_state(
        self,
        reference: GridComposableMapping,
        moving: GridComposableMapping,
        parameters: RegistrationParameters,
        rank: int | None,
        device: torch_device,
    ) -> None:
        n_reference_channels = reference.sample().channels_shape[0]
        n_moving_channels = moving.sample().channels_shape[0]
        n_stage_channels = 1 if self.channel_mode == "first" else 2
        n_dims = len(reference.coordinate_system.spatial_shape)
        self.feature_extractors = []
        if rank in (0, None):
            self.feature_extractors.append(
                FeatureExtractor(
                    n_dims=n_dims,
                    n_input_channels=n_stage_channels * n_reference_channels,
                    n_hidden_features=(
                        parameters.feature_extraction_parameters_reference.n_hidden_features
                    ),
                    n_output_channels=parameters.feature_extraction_parameters_moving.n_features,
                ).to(device=device, dtype=reference.dtype)
            )
        if rank in (1, None):
            self.feature_extractors.append(
                FeatureExtractor(
                    n_dims=n_dims,
                    n_input_channels=n_stage_channels * n_moving_channels,
                    n_hidden_features=(
                        parameters.feature_extraction_parameters_moving.n_hidden_features
                    ),
                    n_output_channels=parameters.feature_extraction_parameters_moving.n_features,
                ).to(device=device, dtype=moving.dtype)
            )

    def registration_stage_optimizers(
        self,
        parameters: AffineStageParameters | DenseStageParameters,
    ) -> Sequence[Adam]:
        return [
            Adam(
                feature_extractor.parameters(),
                lr=parameters.feature_learning_rate,
            )
            for feature_extractor in self.feature_extractors
        ]

    def sampled_masked_loss(
        self,
        direction_index: int,
        reference_initialized: GridComposableMapping,
        registered_moving: GridComposableMapping,
        reference_image_parameters: ImageParameters,
        similarity_coordinates: CoordinateSystem,
    ):
        """compute LoCoR's local least-squares loss from sampled mappings.

        unlike the default metric hook, this samples the full current stage
        grid first so the feature extractor produces global feature images.
        the local least-squares loss then samples windows around the roi
        coordinates from those feature images.
        """
        reference_values, reference_mask = reference_initialized.sample().generate()
        registered_moving_values, registered_moving_mask = (
            registered_moving.sample().generate()
        )
        reference_values = self._selected_mapping_channels(reference_values)
        registered_moving_values = self._selected_mapping_channels(
            registered_moving_values
        )
        features_moving = self.feature_extractors[direction_index](registered_moving_values)
        similarity_sampler = _similarity_sampler(
            reference_initialized,
            reference_image_parameters,
        )
        with no_sampling_cache():
            loss = local_least_squares_error(
                samplable_volume(
                    features_moving,
                    mask=registered_moving_mask,
                    coordinate_system=reference_initialized.coordinate_system,
                ),
                samplable_volume(
                    reference_values,
                    mask=reference_mask,
                    coordinate_system=reference_initialized.coordinate_system,
                ),
                sampler=similarity_sampler,
                coordinates=similarity_coordinates,
                regularization=reference_image_parameters.matrix_solve_epsilon,
                eps=reference_image_parameters.similarity_logarithm_epsilon,
            ).mean()
        return loss, prod(similarity_coordinates.spatial_shape)
