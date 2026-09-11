from abc import ABC, abstractmethod


class Metric(ABC):
    """define the metric lifecycle shared by downstream evaluations."""

    name: str
    is_symmetric: bool
    channel_mode: str
    preprocess_spatial_multiple: int = 1
    # Optional memory policy; metrics without a specialized path ignore it.
    memory_efficient_backward: bool = False
    differentiable_in_fixed_image: bool = True

    @abstractmethod
    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        """prepare one solver-filtered mapping for similarity evaluation."""

    @abstractmethod
    def initialize_pair(self, fixed, moving):
        """initialize metric-owned state for one fixed and moving pair."""

    @abstractmethod
    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        """optionally fit metric state while the deformation stays fixed."""

    @abstractmethod
    def initialize_fixed_cache(self, fixed, cache_key=0):
        """prepare fixed-image state for repeated loss calls."""

    @abstractmethod
    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        """score all candidate displacements on one regular control grid."""

    @abstractmethod
    def loss(
        self,
        fixed,
        warped_moving,
        cache_key=None,
        visualization_dir=None,
    ):
        """score both inputs directly; an explicit key opts into a fixed cache."""

    @abstractmethod
    def optimizers(self):
        """return optimizers for metric-owned trainable state."""


class EncodedMetric(Metric):
    """factor a metric into reusable representations and pair comparison."""

    @abstractmethod
    def encode(self, volumes):
        """encode one batch of volumes independently of its comparison partner."""

    @abstractmethod
    def compare(self, first_encodings, second_encodings):
        """return one higher-is-better score per aligned encoding pair."""
