class RegistrationSolver:
    """base interface for optimizers that estimate reference-to-moving warps."""

    name = "base"

    def register(self, cfg, metric, sample, sample_dir):
        """estimate a transform for one registration sample.

        implementations own the optimization loop and call the metric either as
        a plain tensor loss or through its registration-time hooks.
        return values must include `history`, a non-empty list of rows with
        `step` and `loss`, so visualization and logging stay solver-agnostic.
        return values must also include `debug_warped`, a list of rows with
        `step` and `warped_moving`, for configured optimization-step snapshots.
        """
        raise NotImplementedError
