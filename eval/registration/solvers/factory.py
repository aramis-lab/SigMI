from eval.registration.metrics.factory import build_metric
from eval.registration.solvers.convex_adam import ConvexAdamSolver
from eval.registration.solvers.locor import LocorSolver


def build_solver(registration_cfg, device, model):
    solver_name = registration_cfg.solver.name
    if solver_name == "locor":
        return LocorSolver(registration_cfg=registration_cfg, device=device)
    if solver_name == "convex_adam":
        convex_stage_metric_cfg = registration_cfg.solver.convex_stage_metric
        convex_stage_metric = (
            None
            if convex_stage_metric_cfg is None
            else build_metric(convex_stage_metric_cfg, model=model)
        )
        return ConvexAdamSolver(
            registration_cfg=registration_cfg,
            device=device,
            convex_stage_metric=convex_stage_metric,
        )
    raise ValueError(f"Unsupported registration solver: {solver_name}")
