from abc import ABC, abstractmethod


class RegistrationSolver(ABC):
    """define the contract for fixed-to-moving registration solvers."""

    name: str
    standalone = False

    @abstractmethod
    def register(self, metric, sample, sample_dir):
        """estimate a transform for one registration sample.

        modular implementations call metrics with coordinate-aware mappings;
        standalone approaches require metric=None. outputs use the evaluator's
        tensor displacement convention.
        """
