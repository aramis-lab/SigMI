class RegistrationSolver:
    """base interface for optimizers that estimate reference-to-moving warps."""

    name = "base"

    def register(self, cfg, metric, sample, sample_dir):
        """estimate a transform for one registration sample.

        implementations own the optimization loop and call the metric either as
        a plain tensor loss or through its registration-time hooks.
        """
        raise NotImplementedError
