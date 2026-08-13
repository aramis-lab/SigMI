import argparse
from pathlib import Path
import sys

from omegaconf import OmegaConf
import torch

from data.registration_transforms import identity_affine
from eval.registration.metrics.mindssc import MINDSSCMetric
import eval.registration.metrics.mindssc as mindssc_module
from eval.registration.solvers.convex_adam import ConvexAdamSolver
import eval.registration.solvers.convex_adam as modular_solver
from eval.registration.upstream_parity.common import (
    ComparisonReport,
    checked_out_commit,
    compare_optimizer_records,
    optimizer_recorder,
)


UPSTREAM_COMMIT = "b229e52e44b114e2040a503334c92269750c16b2"


def _metric_cfg():
    return OmegaConf.create(
        {
            "name": "mindssc",
            "requires_checkpoint": False,
            "radius": 1,
            "dilation": 2,
            "mask": {
                "erosion_kernel_size": 3,
                "erosion_threshold": 0.9,
                "downsample_factor": 2,
            },
            "loss_scale": 12.0,
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
        }
    )


def _registration_cfg(n_iterations):
    return OmegaConf.create(
        {
            "solver": {
                "name": "convex_adam",
                "use_masks": True,
                "convex_stage_metric": None,
                "coupled_convex_variant": "convex_adam",
                "lambda_weight": 1.25,
                "grid_spacing": 2,
                "displacement_half_width": 1,
                "n_iterations": n_iterations,
                "final_smoothing": 0,
                "final_smoothing_passes": 3,
                "adam_grid_spacing": 2,
                "adam_smoothing_kernel": 3,
                "adam_smoothing_passes": 3,
                "learning_rate": 1.0,
                "adam_betas": [0.9, 0.999],
                "adam_epsilon": 1.0e-8,
                "adam_weight_decay": 0.0,
                "inverse_consistency": True,
                "inverse_consistency_iterations": 15,
                "dtype": "float32",
            },
            "visualization": {"step_indices": []},
        }
    )


def _sample(case):
    generator = torch.Generator().manual_seed(16)
    fixed = torch.rand((12, 12, 12), generator=generator)
    moving = fixed.clone() if case == "identity" else torch.roll(fixed, shifts=1, dims=2)
    return fixed, moving


def _project_upstream_output(displacement):
    return torch.from_numpy(displacement).permute(3, 0, 1, 2).flip(0).float()


def _run_upstream(module, fixed, moving, n_iterations):
    traces = {
        "features": [],
        "costs": [],
        "coupled": [],
        "inverse": [],
        "optimizers": [],
    }
    original_extract = module.extract_features
    original_correlate = module.correlate
    original_coupled = module.coupled_convex
    original_inverse = module.inverse_consistency
    original_adam = torch.optim.Adam

    def extract_features(*args, **kwargs):
        outputs = original_extract(*args, **kwargs)
        traces["features"].append(tuple(value.detach().cpu().clone() for value in outputs))
        return outputs

    def correlate(*args, **kwargs):
        outputs = original_correlate(*args, **kwargs)
        traces["costs"].append(tuple(value.detach().cpu().clone() for value in outputs))
        return outputs

    def coupled_convex(*args, **kwargs):
        output = original_coupled(*args, **kwargs)
        traces["coupled"].append(output.detach().cpu().clone())
        return output

    def inverse_consistency(*args, **kwargs):
        outputs = original_inverse(*args, **kwargs)
        traces["inverse"].append(tuple(value.detach().cpu().clone() for value in outputs))
        return outputs

    module.extract_features = extract_features
    module.correlate = correlate
    module.coupled_convex = coupled_convex
    module.inverse_consistency = inverse_consistency
    torch.optim.Adam = optimizer_recorder(original_adam, traces["optimizers"])
    output = module.convex_adam_pt(
        img_fixed=fixed,
        img_moving=moving,
        mind_r=1,
        mind_d=2,
        lambda_weight=1.25,
        grid_sp=2,
        disp_hw=1,
        selected_niter=n_iterations,
        selected_smooth=0,
        grid_sp_adam=2,
        ic=True,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    torch.optim.Adam = original_adam
    module.extract_features = original_extract
    module.correlate = original_correlate
    module.coupled_convex = original_coupled
    module.inverse_consistency = original_inverse
    return _project_upstream_output(output), traces


def _run_modular(fixed, moving, n_iterations):
    traces = {
        "features": [],
        "costs": [],
        "coupled": [],
        "inverse": [],
        "optimizers": [],
    }
    original_mindssc = mindssc_module.MINDSSC
    original_cost = modular_solver._cost_volume
    original_coupled = modular_solver.coupled_convex
    original_inverse = modular_solver.inverse_consistency
    original_adam = torch.optim.Adam

    def mindssc(*args, **kwargs):
        output = original_mindssc(*args, **kwargs)
        traces["features"].append(output.detach().cpu().clone())
        return output

    def cost_volume(*args, **kwargs):
        output = original_cost(*args, **kwargs)
        traces["costs"].append(
            (output.detach().cpu().clone(), output.argmin(0).detach().cpu().clone())
        )
        return output

    def coupled_convex(*args, **kwargs):
        output = original_coupled(*args, **kwargs)
        traces["coupled"].append(output.detach().cpu().clone())
        return output

    def inverse_consistency(*args, **kwargs):
        outputs = original_inverse(*args, **kwargs)
        traces["inverse"].append(tuple(value.detach().cpu().clone() for value in outputs))
        return outputs

    mindssc_module.MINDSSC = mindssc
    modular_solver._cost_volume = cost_volume
    modular_solver.coupled_convex = coupled_convex
    modular_solver.inverse_consistency = inverse_consistency
    torch.optim.Adam = optimizer_recorder(original_adam, traces["optimizers"])
    sample = {
        "sample_id": "upstream-parity",
        "fixed": fixed[None, None],
        "moving": moving[None, None],
        "fixed_mask": None,
        "moving_mask": None,
        "spacing_xyz": torch.ones(3),
        "fixed_nifti_affine": torch.eye(4, dtype=torch.float64),
        "moving_nifti_affine": torch.eye(4, dtype=torch.float64),
        "initial_affine": identity_affine(),
    }
    output = ConvexAdamSolver(
        registration_cfg=_registration_cfg(n_iterations),
        device="cpu",
        convex_stage_metric=None,
    ).register(
        metric=MINDSSCMetric(_metric_cfg()),
        sample=sample,
        sample_dir=None,
    )["displacement"]
    torch.optim.Adam = original_adam
    mindssc_module.MINDSSC = original_mindssc
    modular_solver._cost_volume = original_cost
    modular_solver.coupled_convex = original_coupled
    modular_solver.inverse_consistency = original_inverse
    return output, traces


def _compare_case(report, case, upstream_module, n_iterations):
    fixed, moving = _sample(case)
    torch.manual_seed(0)
    upstream_output, upstream = _run_upstream(
        upstream_module,
        fixed,
        moving,
        n_iterations,
    )
    torch.manual_seed(0)
    modular_output, modular = _run_modular(fixed, moving, n_iterations)

    assert len(modular["features"]) == 2
    assert len(upstream["features"]) == 1
    for direction, modular_features, upstream_features in zip(
        ("fixed", "moving"),
        modular["features"],
        upstream["features"][0],
    ):
        report.close(
            f"{case}/mindssc/{direction}",
            modular_features,
            upstream_features,
        )
    assert len(modular["costs"]) == len(upstream["costs"]) == 2
    for direction, modular_cost, upstream_cost in zip(
        ("forward", "reverse"),
        modular["costs"],
        upstream["costs"],
    ):
        report.close(
            f"{case}/convex/{direction}/cost_volume",
            modular_cost[0],
            upstream_cost[0],
        )
        report.exact(
            f"{case}/convex/{direction}/argmin",
            modular_cost[1],
            upstream_cost[1],
        )
    assert len(modular["coupled"]) == len(upstream["coupled"]) == 2
    for direction, modular_field, upstream_field in zip(
        ("forward", "reverse"),
        modular["coupled"],
        upstream["coupled"],
    ):
        report.close(
            f"{case}/convex/{direction}/coupled_field",
            modular_field,
            upstream_field,
        )
    assert len(modular["inverse"]) == len(upstream["inverse"]) == 1
    for direction, modular_field, upstream_field in zip(
        ("forward", "reverse"),
        modular["inverse"][0],
        upstream["inverse"][0],
    ):
        report.close(
            f"{case}/inverse_consistency/{direction}",
            modular_field,
            upstream_field,
        )
    compare_optimizer_records(
        report,
        modular["optimizers"],
        upstream["optimizers"],
        prefix=f"{case}/adam",
    )
    report.close(
        f"{case}/final_displacement",
        modular_output,
        upstream_output,
        atol=1.0e-5,
        rtol=1.0e-5,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream-root",
        type=Path,
        default=Path(__file__).parent / ".upstream" / "convexAdam",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results" / "convex_adam.json",
    )
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument(
        "--case",
        choices=("all", "translation", "identity"),
        default="all",
    )
    args = parser.parse_args()
    commit = checked_out_commit(args.upstream_root, UPSTREAM_COMMIT)
    sys.path.insert(0, str(args.upstream_root / "src"))
    import convexAdam.convex_adam_MIND as upstream_module

    report = ComparisonReport("ConvexAdam + MIND-SSC upstream parity")
    cases = ("translation", "identity") if args.case == "all" else (args.case,)
    for case in cases:
        _compare_case(report, case, upstream_module, int(args.iterations))
    report.write(
        args.output,
        {
            "upstream_repository": "https://github.com/multimodallearning/convexAdam",
            "upstream_commit": commit,
            "device": "cpu",
            "iterations": int(args.iterations),
            "cases": list(cases),
        },
    )


if __name__ == "__main__":
    main()
