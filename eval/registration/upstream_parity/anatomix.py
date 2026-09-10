import argparse
import hashlib
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from data.registration_transforms import identity_affine
from eval.metrics.anatomix import AnatomixMetric
import eval.metrics.anatomix as modular_metric
from eval.metrics.mindssc import fill_masked_image
from eval.registration.solvers.convex_adam import ConvexAdamSolver
import eval.registration.solvers.convex_adam as modular_solver
from eval.registration.upstream_parity.common import (
    ComparisonReport,
    checked_out_commit,
    compare_optimizer_records,
    optimizer_recorder,
)


UPSTREAM_COMMIT = "a29b8a8e17b8667554014cf6003520587ef4af6f"
CHECKPOINT_SHA256 = "1365d7b6e44d3d9b8b5e69f1b04dba1d6dd74920ae432aa4e53632f217aad1b9"
SPATIAL_SIZE = 16
ROI_SIZE = 128


def _metric_cfg(checkpoint_path):
    return OmegaConf.create(
        {
            "name": "anatomix",
            "checkpoint_path": str(checkpoint_path),
            "feature_scale": 0.1,
            "loss_scale": 12.0,
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
            "mind": {
                "enabled": True,
                "radius": 1,
                "dilation": 2,
                "mask": {
                    "erosion_kernel_size": 3,
                    "erosion_threshold": 0.9,
                    "downsample_factor": 2,
                },
            },
            "model": {
                "num_downs": 4,
                "channel_multiplier": 16,
                "output_channels": 16,
                "norm": "batch",
                "interpolation": "nearest",
                "pooling": "Max",
            },
            "sliding_window": {
                "roi_size": [ROI_SIZE, ROI_SIZE, ROI_SIZE],
                "batch_size": 2,
                "overlap": 0.8,
                "sigma_scale": 0.25,
                "mode": "gaussian",
            },
        }
    )


def _registration_cfg(n_iterations):
    return OmegaConf.create(
        {
            "dataset": {},
            "solver": {
                "use_masks": True,
                "name": "convex_adam",
                "convex_stage_metric": None,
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
            "visualization": {},
        }
    )


def _sample():
    axis = torch.linspace(-1.0, 1.0, SPATIAL_SIZE)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    fixed = (
        520.0 * x
        + 110.0 * y
        + 260.0 * torch.exp(-((x - 0.2).square() + y.square() + z.square()) / 0.2)
    )
    moving = torch.roll(fixed, shifts=1, dims=2) * 0.004 + 0.2
    return fixed.float(), moving.float()


def _mask():
    mask = torch.zeros((1, 1, SPATIAL_SIZE, SPATIAL_SIZE, SPATIAL_SIZE))
    mask[:, :, 2:-2, 2:-2, 2:-2] = 1
    return mask.bool()


def _project_upstream_output(displacement):
    return displacement[0].contiguous().cpu().float()


def _unexpected_huggingface_download(*args, **kwargs):
    _ = args, kwargs
    raise AssertionError("the pinned local-checkpoint check must not download weights")


def _run_upstream(modules, checkpoint_path, fixed, moving, n_iterations):
    utils = modules["utils"]
    instance = modules["instance"]
    traces = {
        "network": [],
        "mind": [],
        "merged": [],
        "costs": [],
        "coupled": [],
        "inverse": [],
        "optimizers": [],
    }
    original_tensor_cuda = torch.Tensor.cuda
    original_module_cuda = torch.nn.Module.cuda
    original_half = torch.Tensor.half
    original_correlate = instance.correlate
    original_coupled = instance.coupled_convex
    original_inverse = instance.inverse_consistency
    original_adam = torch.optim.Adam

    def tensor_cuda(self, *args, **kwargs):
        _ = args, kwargs
        return self

    def module_cuda(self, *args, **kwargs):
        _ = args, kwargs
        return self

    def tensor_half(self, *args, **kwargs):
        _ = args, kwargs
        return self.float()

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

    torch.Tensor.cuda = tensor_cuda
    torch.nn.Module.cuda = module_cuda
    torch.Tensor.half = tensor_half
    instance.correlate = correlate
    instance.coupled_convex = coupled_convex
    instance.inverse_consistency = inverse_consistency
    torch.optim.Adam = optimizer_recorder(original_adam, traces["optimizers"])

    model = utils.load_model(
        ckpt_path=str(checkpoint_path),
        num_downs=4,
        ngf=16,
        output_nc=16,
        norm="batch",
        interp="nearest",
        pooling="Max",
    )
    network_fixed, network_moving = utils.extract_features(
        fixed.numpy(),
        moving.numpy(),
        model,
        None,
        None,
        None,
        None,
    )
    traces["network"] = [
        network_fixed.detach().cpu().clone(),
        network_moving.detach().cpu().clone(),
    ]
    mind_fixed, mind_moving, merged_fixed, merged_moving = instance.merge_features(
        False,
        0.1 * network_fixed,
        0.1 * network_moving,
        None,
        None,
        fixed[None, None],
        moving[None, None],
    )
    traces["mind"] = [
        mind_fixed.detach().cpu().clone(),
        mind_moving.detach().cpu().clone(),
    ]
    traces["merged"] = [
        merged_fixed.detach().cpu().clone(),
        merged_moving.detach().cpu().clone(),
    ]
    with torch.no_grad():
        fixed_smooth = F.avg_pool3d(merged_fixed, 2, stride=2)
        moving_smooth = F.avg_pool3d(merged_moving, 2, stride=2)
    displacement = instance.run_stage1_registration(
        fixed_smooth,
        moving_smooth,
        disp_hw=1,
        grid_sp=2,
        sizes=(SPATIAL_SIZE, SPATIAL_SIZE, SPATIAL_SIZE),
        n_ch=merged_fixed.shape[1],
        ic=True,
    )
    displacement = instance.run_instance_opt(
        displacement,
        merged_fixed,
        merged_moving,
        grid_sp_adam=2,
        lambda_weight=1.25,
        sizes=(SPATIAL_SIZE, SPATIAL_SIZE, SPATIAL_SIZE),
        selected_niter=n_iterations,
        selected_smooth=0,
        lr=1.0,
    )

    torch.optim.Adam = original_adam
    instance.correlate = original_correlate
    instance.coupled_convex = original_coupled
    instance.inverse_consistency = original_inverse
    torch.Tensor.half = original_half
    torch.nn.Module.cuda = original_module_cuda
    torch.Tensor.cuda = original_tensor_cuda
    return _project_upstream_output(displacement), traces


def _legacy_anatomix_coupled_convex(
    ssd,
    ssd_argmin,
    displacement_mesh,
    grid_spacing,
    shape,
):
    """reproduce anatomix's cumulative coupled-convex update."""
    sampled_shape = tuple(int(value) // grid_spacing for value in shape)
    displacement = F.avg_pool3d(
        displacement_mesh.view(3, -1)[:, ssd_argmin.reshape(-1)].reshape(
            1,
            3,
            *sampled_shape,
        ),
        kernel_size=3,
        padding=1,
        stride=1,
    )
    coefficients = torch.tensor([0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    for coefficient in coefficients:
        coupled_argmin = torch.zeros_like(ssd_argmin)
        with torch.no_grad():
            for index in range(sampled_shape[0]):
                coupled = ssd[:, index]
                coupled += coefficient * (
                    displacement_mesh
                    - displacement[:, :, index].reshape(3, 1, -1)
                ).square().sum(0).reshape(-1, sampled_shape[1], sampled_shape[2])
                coupled_argmin[index] = coupled.argmin(0)
        displacement = F.avg_pool3d(
            displacement_mesh.view(3, -1)[:, coupled_argmin.reshape(-1)].reshape(
                1,
                3,
                *sampled_shape,
            ),
            kernel_size=3,
            padding=1,
            stride=1,
        )
    return displacement


def _run_modular(checkpoint_path, fixed, moving, n_iterations):
    traces = {
        "network": [],
        "mind": [],
        "merged": [],
        "costs": [],
        "coupled": [],
        "inverse": [],
        "optimizers": [],
    }
    original_sliding = modular_metric.sliding_window_inference
    original_mindssc = modular_metric.MINDSSC
    original_cost = modular_solver._cost_volume
    original_coupled = modular_solver.coupled_convex
    original_inverse = modular_solver.inverse_consistency
    original_adam = torch.optim.Adam

    def sliding_window(*args, **kwargs):
        output = original_sliding(*args, **kwargs)
        traces["network"].append(output.detach().cpu().clone())
        return output

    def mindssc(*args, **kwargs):
        output = original_mindssc(*args, **kwargs)
        traces["mind"].append(output.detach().cpu().clone())
        return output

    def cost_volume(*args, **kwargs):
        output = original_cost(*args, **kwargs)
        traces["costs"].append(
            (output.detach().cpu().clone(), output.argmin(0).detach().cpu().clone())
        )
        return output

    def coupled_convex(*args, **kwargs):
        output = _legacy_anatomix_coupled_convex(*args, **kwargs)
        traces["coupled"].append(output.detach().cpu().clone())
        return output

    def inverse_consistency(*args, **kwargs):
        outputs = original_inverse(*args, **kwargs)
        traces["inverse"].append(tuple(value.detach().cpu().clone() for value in outputs))
        return outputs

    modular_metric.sliding_window_inference = sliding_window
    modular_metric.MINDSSC = mindssc
    modular_solver._cost_volume = cost_volume
    modular_solver.coupled_convex = coupled_convex
    modular_solver.inverse_consistency = inverse_consistency
    torch.optim.Adam = optimizer_recorder(original_adam, traces["optimizers"])
    metric = AnatomixMetric(_metric_cfg(checkpoint_path))
    sample = {
        "sample_id": "anatomix-upstream-parity",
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
        metric=metric,
        sample=sample,
        sample_dir=None,
    )["displacement"]
    traces["merged"] = [
        torch.cat([traces["mind"][index], 0.1 * traces["network"][index]], dim=1)
        for index in range(2)
    ]

    torch.optim.Adam = original_adam
    modular_solver._cost_volume = original_cost
    modular_solver.coupled_convex = original_coupled
    modular_solver.inverse_consistency = original_inverse
    modular_metric.MINDSSC = original_mindssc
    modular_metric.sliding_window_inference = original_sliding
    return output, traces


def _masked_features(modules, fixed, moving, modular_network, upstream_network):
    instance = modules["instance"]
    original_tensor_cuda = torch.Tensor.cuda
    original_module_cuda = torch.nn.Module.cuda

    def tensor_cuda(self, *args, **kwargs):
        _ = args, kwargs
        return self

    def module_cuda(self, *args, **kwargs):
        _ = args, kwargs
        return self

    torch.Tensor.cuda = tensor_cuda
    torch.nn.Module.cuda = module_cuda
    mask = _mask().float()
    _, _, upstream_fixed, upstream_moving = instance.merge_features(
        True,
        0.1 * upstream_network[0],
        0.1 * upstream_network[1],
        mask[0, 0],
        mask[0, 0],
        fixed[None, None],
        moving[None, None],
    )
    torch.nn.Module.cuda = original_module_cuda
    torch.Tensor.cuda = original_tensor_cuda
    modular_mind = []
    for image in (fixed, moving):
        filled = fill_masked_image(
            image[None, None],
            mask,
            erosion_kernel_size=3,
            erosion_threshold=0.9,
            downsample_factor=2,
        )
        modular_mind.append(
            modular_metric.MINDSSC(
                filled,
                radius=1,
                dilation=2,
                device=torch.device("cpu"),
            )
        )
    modular_fixed = torch.cat(
        [modular_mind[0], 0.1 * modular_network[0] * mask],
        dim=1,
    )
    modular_moving = torch.cat(
        [modular_mind[1], 0.1 * modular_network[1] * mask],
        dim=1,
    )
    return (modular_fixed, modular_moving), (upstream_fixed, upstream_moving)


def _compare_trace(report, modular, upstream):
    for direction, modular_value, upstream_value in zip(
        ("fixed", "moving"),
        modular["network"],
        upstream["network"],
    ):
        report.close(f"translation/network/{direction}", modular_value, upstream_value)
    for trace_name in ("mind", "merged"):
        for direction, modular_value, upstream_value in zip(
            ("fixed", "moving"),
            modular[trace_name],
            upstream[trace_name],
        ):
            report.close(
                f"translation/{trace_name}/{direction}",
                modular_value,
                upstream_value,
            )
    assert len(modular["costs"]) == len(upstream["costs"]) == 2
    for direction, modular_cost, upstream_cost in zip(
        ("forward", "reverse"),
        modular["costs"],
        upstream["costs"],
    ):
        report.close(
            f"translation/convex/{direction}/cost_volume",
            modular_cost[0],
            upstream_cost[0],
        )
        report.exact(
            f"translation/convex/{direction}/argmin",
            modular_cost[1],
            upstream_cost[1],
        )
    for direction, modular_value, upstream_value in zip(
        ("forward", "reverse"),
        modular["coupled"],
        upstream["coupled"],
    ):
        report.close(
            f"translation/convex/{direction}/coupled_field",
            modular_value,
            upstream_value,
        )
    for direction, modular_value, upstream_value in zip(
        ("forward", "reverse"),
        modular["inverse"][0],
        upstream["inverse"][0],
    ):
        report.close(
            f"translation/inverse_consistency/{direction}",
            modular_value,
            upstream_value,
        )
    compare_optimizer_records(
        report,
        modular["optimizers"],
        upstream["optimizers"],
        prefix="translation/adam",
        atol=1.0e-5,
        rtol=1.0e-6,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream-root",
        type=Path,
        default=Path(__file__).parent / ".upstream" / "anatomix",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results" / "anatomix.json",
    )
    parser.add_argument("--iterations", type=int, default=2)
    args = parser.parse_args()
    commit = checked_out_commit(args.upstream_root, UPSTREAM_COMMIT)
    checkpoint_path = (
        args.upstream_root / "model-weights" / "anatomix.pth"
        if args.checkpoint is None
        else args.checkpoint
    )
    checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    assert checkpoint_sha256 == CHECKPOINT_SHA256, (
        f"expected checkpoint {CHECKPOINT_SHA256}, found {checkpoint_sha256}"
    )
    sys.path.insert(0, str(args.upstream_root))
    huggingface_stub = ModuleType("huggingface_hub")
    huggingface_stub.hf_hub_download = _unexpected_huggingface_download
    sys.modules.setdefault("huggingface_hub", huggingface_stub)
    modules = {
        "utils": import_module("anatomix.registration.convex_adam_utils"),
        "instance": import_module("anatomix.registration.instance_optimization"),
    }
    fixed, moving = _sample()
    torch.manual_seed(0)
    upstream_output, upstream = _run_upstream(
        modules,
        checkpoint_path,
        fixed,
        moving,
        int(args.iterations),
    )
    torch.manual_seed(0)
    modular_output, modular = _run_modular(
        checkpoint_path,
        fixed,
        moving,
        int(args.iterations),
    )
    report = ComparisonReport("Anatomix + ConvexAdam upstream parity")
    _compare_trace(report, modular, upstream)
    report.close(
        "translation/final_displacement",
        modular_output,
        upstream_output,
        atol=1.0e-5,
        rtol=1.0e-5,
    )
    modular_masked, upstream_masked = _masked_features(
        modules,
        fixed,
        moving,
        modular["network"],
        upstream["network"],
    )
    for direction, modular_value, upstream_value in zip(
        ("fixed", "moving"),
        modular_masked,
        upstream_masked,
    ):
        report.close(
            f"masked_features/{direction}",
            modular_value,
            upstream_value,
        )
    report.write(
        args.output,
        {
            "upstream_repository": "https://github.com/neel-dey/anatomix",
            "upstream_commit": commit,
            "checkpoint_sha256": checkpoint_sha256,
            "device": "cpu",
            "iterations": int(args.iterations),
            "sliding_window_roi": [ROI_SIZE, ROI_SIZE, ROI_SIZE],
        },
    )


if __name__ == "__main__":
    main()
