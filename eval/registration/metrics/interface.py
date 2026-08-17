from abc import ABC, abstractmethod


class RegistrationMetric(ABC):
    """define the behavior every registration metric must expose."""

    name: str
    is_symmetric: bool
    channel_mode: str
    preprocess_spatial_multiple: int = 1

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
        cache_key=0,
        visualization_dir=None,
    ):
        """score one fixed and transformed-moving mapping pair."""

    @abstractmethod
    def loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
        visualization_dir=None,
    ):
        """compute a weighted loss and backpropagate it."""

    @abstractmethod
    def optimizers(self):
        """return optimizers for metric-owned trainable state."""
