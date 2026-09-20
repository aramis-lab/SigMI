"""restrict upstream bidirectional IO to the moving overlap without masking images."""

from weakref import ref

from icon_registration.losses import LNCC, SquaredLNCC, MINDSSC
from icon_registration.mermaidlite import compute_warped_image_multiNC


def overlap_mask(source_mask, target_mask, coordinates, spacing):
    """pull source support onto the target grid and reject extrapolated samples."""
    warped = compute_warped_image_multiNC(
        source_mask, coordinates, spacing, 1, zero_boundary=True,
    )
    inbounds = ((coordinates >= 0) & (coordinates <= 1)).all(dim=1, keepdim=True)
    # Both interpolation neighbors must be valid; mask membership is not optimized.
    return (target_mask > 0.5) & (warped >= 1 - 1e-6) & inbounds


class OverlapSimilarity:
    """reuse the upstream loss, correcting its support and averaging denominator."""

    isInterpolated = False

    def __init__(self, network):
        self.network = ref(network)
        self.similarity = network.similarity
        assert isinstance(self.similarity, (LNCC, SquaredLNCC, MINDSSC))
        self.masks = None
        self.direction = 0

    def __call__(self, warped_image, target_image, target_mask):
        network = self.network()
        assert self.masks is not None and self.direction < 2
        source_mask = self.masks[self.direction]
        expected_target = self.masks[1 - self.direction]
        assert target_mask is expected_target
        coordinates = (network.phi_AB_vectorfield, network.phi_BA_vectorfield)[self.direction]
        self.direction += 1
        valid = overlap_mask(source_mask, target_mask, coordinates, network.spacing)
        count = valid.sum()
        assert count > 0, "MultiGradICON IO has no valid image overlap"
        loss = self.similarity(warped_image, target_image, valid.to(target_image.dtype))
        # Upstream averages masked scores over the whole grid, not the valid support.
        scale = valid.numel() / count
        if isinstance(self.similarity, MINDSSC):
            return loss * scale
        return 1 - (1 - loss) * scale


def _prepare_masks(network, args, kwargs):
    network.similarity.masks = (kwargs["mask_A"], kwargs["mask_B"])
    assert all(mask is not None for mask in network.similarity.masks)
    network.similarity.direction = 0


def _release_masks(network, args, output):
    network.similarity.masks = None


def enable_overlap_masking(network):
    """adapt only the similarity calls; preserve upstream network and regularizer code."""
    assert not network.apply_intensity_conservation_loss
    network.similarity = OverlapSimilarity(network)
    network.register_forward_pre_hook(_prepare_masks, with_kwargs=True)
    network.register_forward_hook(_release_masks)
