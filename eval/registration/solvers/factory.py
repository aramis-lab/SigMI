from eval.registration.solvers.identity import IdentitySolver
from eval.registration.solvers.locor import LocorSolver
from eval.registration.solvers.torch_affine import TorchAffineSolver


def build_solver(registration_cfg, device):
    solver_name = registration_cfg.solver.name
    if solver_name == "identity":
        return IdentitySolver()
    if solver_name == "torch_affine":
        return TorchAffineSolver(registration_cfg=registration_cfg, device=device)
    if solver_name == "locor":
        return LocorSolver(registration_cfg=registration_cfg, device=device)
    raise ValueError(f"Unsupported registration solver: {solver_name}")
