def metric_channel_mode(metric_cfg):
    """read and validate the metric's solver-independent channel selection."""
    channel_mode = metric_cfg.channel_mode
    assert channel_mode in ("first", "all"), "metric channel_mode must be 'first' or 'all'"
    return channel_mode


class RegistrationMetric:
    """base interface for differentiable registration similarities.

    metrics can optionally own state that is initialized and optimized by
    registration solvers such as the LoCoR pipeline.
    """

    name = "base"
    is_symmetric = False
    channel_mode = "first"

    def init_fixed(self, fixed, cache_key=0):
        """prepare fixed-image state that can be reused across loss calls.

        most metrics have nothing to cache; patch encoders can override this.
        """
        return None

    def loss(self, fixed, warped_moving):
        """score a fully materialized fixed/warped pair.

        simple solvers call this directly when they optimize tensors outside a
        solver-specific image sampling pipeline. returns loss and patch count.
        """
        raise NotImplementedError

    def loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
    ):
        """compute a weighted loss and backpropagate it.

        patch metrics override this to release each chunk's graph immediately.
        """
        _ = cache_key
        loss, patch_count = self.loss(fixed=fixed, warped_moving=warped_moving)
        (weight * loss).backward(retain_graph=retain_graph)
        return loss.detach(), patch_count

    def initialize_registration_state(self, reference, moving, parameters, rank, device):
        """initialize metric-owned state for a registration run.

        most metrics do nothing here; LoCoR uses it to create learned feature
        extractors after the solver has normalized and placed images on device.
        """
        return None

    def registration_stage_optimizers(self, parameters):
        """return optimizers for metric-owned stage parameters.

        solvers include these in each registration stage so metrics with
        learnable state can update alongside affine or dense transform params.
        """
        return []

    def init_fixed_from_mapping(
        self,
        direction_index,
        reference_initialized,
    ):
        """prepare one fixed mapping for repeated loss calls when useful."""
        return None

    def sampled_masked_loss(
        self,
        direction_index,
        reference_initialized,
        registered_moving,
        reference_image_parameters,
        similarity_coordinates,
    ):
        """sample mappings, mask their shared valid region, and compute loss.

        metrics own any further spatial sampling or patching. LoCoR overrides
        this to evaluate Gaussian windows directly from its mappings. returns
        loss and patch count.
        """
        _ = direction_index, reference_image_parameters, similarity_coordinates
        fixed, warped_moving, valid_mask = self._sample_image_pair_and_valid_mask(
            reference_initialized=reference_initialized,
            registered_moving=registered_moving,
        )
        return self._masked_loss(
            fixed=fixed,
            warped_moving=warped_moving,
            valid_mask=valid_mask,
        )

    def sampled_masked_loss_and_backward(
        self,
        direction_index,
        reference_initialized,
        registered_moving,
        reference_image_parameters,
        similarity_coordinates,
        weight,
        retain_graph,
    ):
        """backpropagate one weighted loss computed from sampled mappings."""
        loss, patch_count = self.sampled_masked_loss(
            direction_index=direction_index,
            reference_initialized=reference_initialized,
            registered_moving=registered_moving,
            reference_image_parameters=reference_image_parameters,
            similarity_coordinates=similarity_coordinates,
        )
        (weight * loss).backward(retain_graph=retain_graph)
        return loss.detach(), patch_count

    def _masked_loss(self, fixed, warped_moving, valid_mask):
        return self.loss(fixed * valid_mask, warped_moving * valid_mask)

    def _sample_image_pair_and_valid_mask(
        self,
        reference_initialized,
        registered_moving,
    ):
        reference_values, reference_mask = reference_initialized.sample().generate()
        registered_values, registered_mask = registered_moving.sample().generate()
        assert reference_mask is not None, "sampled metric mappings must carry a mask"
        assert registered_mask is not None, "sampled metric mappings must carry a mask"
        valid_mask = (reference_mask & registered_mask).to(reference_values.dtype)
        return (
            self._selected_mapping_channels(reference_values),
            self._selected_mapping_channels(registered_values),
            valid_mask,
        )

    def _selected_mapping_channels(self, values):
        if self.channel_mode == "first":
            return values[:, :1]
        assert self.channel_mode == "all", "metric channel_mode must be 'first' or 'all'"
        return values
