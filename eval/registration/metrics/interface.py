class RegistrationMetric:
    """base interface for differentiable registration similarities.

    metrics can optionally own state that is initialized and optimized by
    registration solvers such as the LoCoR pipeline.
    """

    name = "base"

    def loss(self, fixed, warped_moving):
        """score a fully materialized fixed/warped pair.

        simple solvers call this directly when they optimize tensors outside a
        solver-specific image sampling pipeline.
        """
        raise NotImplementedError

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

    def registration_roi_loss(
        self,
        direction_index,
        reference_initialized,
        registered_moving,
        reference_image_parameters,
        similarity_coordinates,
    ):
        """compute loss on the solver's current region of interest.

        the default path resolves the lazy coordinate-transform chain by
        sampling fixed and warped moving images on `similarity_coordinates`,
        then delegates to the metric's masked tensor loss.

        this happens in the metric hook because LoCoR's own metric cannot use
        that default roi materialization: it needs global stage-grid views to
        extract learned feature images before evaluating local least-squares
        windows centered on the roi coordinates.
        """
        _ = direction_index, reference_image_parameters
        fixed, warped_moving, valid_mask = self._sample_registration_intensity_pair(
            reference_initialized=reference_initialized,
            registered_moving=registered_moving,
            similarity_coordinates=similarity_coordinates,
        )
        return self._masked_loss(
            fixed=fixed,
            warped_moving=warped_moving,
            valid_mask=valid_mask,
        )

    def _masked_loss(self, fixed, warped_moving, valid_mask):
        return self.loss(fixed * valid_mask, warped_moving * valid_mask)

    def _sample_registration_intensity_pair(
        self,
        reference_initialized,
        registered_moving,
        similarity_coordinates,
    ):
        reference_values, reference_mask = (
            reference_initialized.sample_to(similarity_coordinates).generate()
        )
        registered_values, registered_mask = (
            registered_moving.sample_to(similarity_coordinates).generate()
        )
        assert reference_mask is not None, "registration metric samples must carry a mask"
        assert registered_mask is not None, "registration metric samples must carry a mask"
        valid_mask = (reference_mask & registered_mask).to(reference_values.dtype)
        return reference_values[:, :1], registered_values[:, :1], valid_mask
