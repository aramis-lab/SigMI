from eval.registration.solvers.convex_adam import ConvexAdamSolver
from eval.registration.solvers.factory import build_solver
from eval.registration.solvers.identity import IdentitySolver
from eval.registration.solvers.interface import RegistrationSolver
from eval.registration.solvers.locor import LocorSolver, register_locor
from eval.registration.solvers.torch_affine import TorchAffineSolver

__all__ = [
    "ConvexAdamSolver",
    "IdentitySolver",
    "LocorSolver",
    "RegistrationSolver",
    "TorchAffineSolver",
    "build_solver",
    "register_locor",
]
