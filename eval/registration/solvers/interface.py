from abc import ABC, abstractmethod


class RegistrationSolver(ABC):
    """define the contract for fixed-to-moving registration solvers."""

    name: str

    @abstractmethod
    def register(self, metric, sample, sample_dir):
        """estimate a transform for one registration sample.

        implementations own the optimization loop and call metrics exclusively
        with coordinate-aware mappings. outputs use the evaluator's tensor
        displacement convention.
        """
