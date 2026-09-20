from eval.metrics.factory import build_metric
from eval.registration.solvers.synthmorph import SynthMorphSolver
from eval.registration.solvers.ants_syn import ANTsSyNSolver
from eval.registration.solvers.convex_adam import ConvexAdamSolver
from eval.registration.solvers.locor import LoCoRSolver
from eval.registration.solvers.multigradicon import MultiGradICONSolver
from eval.registration.solvers.multires_svf import MultiResSVFSolver
from eval.registration.solvers.fireants_syn import FireANTsSyNSolver


SOLVERS = {
    solver.name: solver
    for solver in (
        ANTsSyNSolver, LoCoRSolver, MultiGradICONSolver, SynthMorphSolver,
        ConvexAdamSolver, MultiResSVFSolver, FireANTsSyNSolver,
    )
}
# Both upstream variants share the same evaluator adapter.
SOLVERS["locor_remind2reg"] = LoCoRSolver


def validate_solver_metric(registration_cfg):
    """reject external metrics for approaches that own their full registration."""
    solver_name = registration_cfg.solver.name
    if solver_name not in SOLVERS:
        raise ValueError(f"Unsupported registration solver: {solver_name}")
    solver_type = SOLVERS[solver_name]
    if solver_type.standalone:
        assert registration_cfg.metric is None, (
            f"standalone solver {solver_type.name} requires eval.registration.metric=null"
        )


def build_solver(registration_cfg, device, model):
    validate_solver_metric(registration_cfg)
    solver_name = registration_cfg.solver.name
    if solver_name == "synthmorph":
        return SynthMorphSolver(registration_cfg=registration_cfg, device=device)
    if solver_name == "fireants_syn":
        return FireANTsSyNSolver(registration_cfg=registration_cfg, device=device)
    if solver_name == "multires_svf":
        return MultiResSVFSolver(registration_cfg=registration_cfg, device=device)
    if solver_name == "multigradicon":
        return MultiGradICONSolver(registration_cfg=registration_cfg, device=device)
    if solver_name in ("locor", "locor_remind2reg"):
        return LoCoRSolver(registration_cfg=registration_cfg, device=device)
    if solver_name == "ants_syn":
        return ANTsSyNSolver(
            registration_cfg=registration_cfg,
            device=device,
        )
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
