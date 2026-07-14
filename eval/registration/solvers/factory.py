from eval.registration.solvers.identity import IdentitySolver
from eval.registration.solvers.locor import LocorSolver
from eval.registration.solvers.torch_affine import TorchAffineSolver


def build_solver(cfg):
    solver_name = cfg.eval.registration.solver.name
    if solver_name == "identity":
        return IdentitySolver()
    if solver_name == "torch_affine":
        return TorchAffineSolver()
    if solver_name == "locor":
        return LocorSolver(cfg=cfg)
    raise ValueError(f"Unsupported registration solver: {solver_name}")
