class RegistrationSolver:
    """base interface for optimizers that estimate reference-to-moving warps."""

    name = "base"

    def register(self, metric, sample, sample_dir):
        """estimate a transform for one registration sample.

        implementations own the optimization loop and call the metric either as
        a plain tensor loss or through its registration-time hooks.
        return values must include `history`, a non-empty list of rows with
        `step` and `loss`, so visualization and logging stay solver-agnostic.
        return values must also include `debug_warped`, a list of rows with
        `step` and `warped_moving`, for configured optimization-step snapshots.
        `mean_original_resolution_patch_count` reports the mean patch count
        returned by metric calls in the solver's full-resolution stage.
        `displacement` is a CPU float32 fixed-grid sampling displacement in
        voxel units, shaped (3,x,y,z), with channels ordered x, y, z.
        evaluators and exporters use this as the canonical transform output.
        """
        raise NotImplementedError
