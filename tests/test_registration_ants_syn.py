from pathlib import Path

import ants
import nibabel as nib
import numpy as np
import pytest
from omegaconf import OmegaConf
import torch

from data.registration_transforms import identity_affine
from eval.registration.mapping_utils import sample_image_pair_and_valid_mask
import eval.registration.solvers.ants_syn as ants_syn_module
from eval.registration.solvers.ants_syn import (
    ANTsSyNSolver,
    _ants_mask,
    _evaluator_displacement_from_ants_warp,
    _run_ants_registration,
    _warp_values,
)


class _IdentityFeatureMetric:
    name = "identity_features"
    channel_mode = "all"
    preprocess_spatial_multiple = 1

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        _ = role
        assert output_coordinate_system is None
        return mapping_filter(image)

    def initialize_pair(self, fixed, moving):
        _ = fixed, moving

    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        _ = fixed, moving

    def initialize_fixed_cache(self, fixed, cache_key=0):
        _ = fixed, cache_key

    def loss(self, fixed, warped_moving, cache_key=0, visualization_dir=None):
        _ = cache_key, visualization_dir
        fixed_values, moving_values, valid_mask = (
            sample_image_pair_and_valid_mask(
                fixed,
                warped_moving,
                self.channel_mode,
            )
        )
        square_error = (fixed_values - moving_values).square() * valid_mask
        return square_error.sum() / valid_mask.expand_as(square_error).sum()

    def optimizers(self):
        return []


def _solver_cfg(metric_name="mean_squares", n_iterations=1):
    metric = {
        "name": metric_name,
        "weight": 0.1 if metric_name == "mean_squares" else 1.0,
        "parameter": 1 if metric_name == "mean_squares" else 48,
        "sampling_strategy": "Random",
        "sampling_fraction": 1.0,
    }
    return OmegaConf.create(
        {
            "dataset": {},
            "solver": {
                "use_masks": True,
                "name": "ants_syn",
                "gradient_step": 0.15,
                "iterations": [n_iterations],
                "shrink_factors": [1],
                "smoothing_sigmas": [0],
                "smoothing_units": "vox",
                "interpolation": "Linear",
                "verbose": False,
                "metric": metric,
            },
            "visualization": {},
        }
    )


def _sample(tmp_path, spatial_shape=(24, 26, 28)):
    axes = [torch.linspace(-1.0, 1.0, size) for size in spatial_shape]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    fixed = torch.exp(-8.0 * (x.square() + y.square() + z.square()))[None, None]
    moving = torch.roll(fixed, shifts=1, dims=2)
    mask = torch.ones_like(fixed, dtype=torch.bool)
    affine = torch.eye(4, dtype=torch.float64)
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    nib.save(nib.Nifti1Image(fixed[0, 0].numpy(), affine.numpy()), fixed_path)
    nib.save(nib.Nifti1Image(moving[0, 0].numpy(), affine.numpy()), moving_path)
    return {
        "sample_id": "ants-syn-test",
        "fixed": fixed.float(),
        "moving": moving.float(),
        "fixed_mask": mask,
        "moving_mask": mask.clone(),
        "fixed_nifti_affine": affine,
        "moving_nifti_affine": affine.clone(),
        "fixed_path": fixed_path,
        "moving_path": moving_path,
        "initial_affine": identity_affine(),
    }


def test_ants_mask_is_a_binary_mask_image():
    reference = ants.from_numpy(np.zeros((3, 4, 5), dtype=np.float32))
    mask = torch.zeros((1, 1, 3, 4, 5), dtype=torch.bool)
    mask[:, :, 1:, 2:, 3:] = True

    mask_image = _ants_mask(reference, mask)

    assert mask_image.pixeltype == "unsigned char"
    np.testing.assert_array_equal(
        mask_image.numpy(),
        mask[0, 0].numpy().astype(np.uint8),
    )


def test_ants_syn_builds_literal_anatomix_paper_arguments(monkeypatch, tmp_path):
    fixed = ants.from_numpy(np.ones((8, 9, 10), dtype=np.float32))
    moving = ants.from_numpy(np.ones((8, 9, 10), dtype=np.float32))
    mask = ants.from_numpy(np.ones((8, 9, 10), dtype=np.float32))
    cfg = OmegaConf.load("config/eval/registration/solver/ants_syn.yaml")
    captured = {}

    def _registration(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr(
        ants_syn_module,
        "get_lib_fn",
        lambda name: _registration,
    )
    _run_ants_registration(
        solver_cfg=cfg,
        fixed_images=[fixed],
        moving_images=[moving],
        fixed_mask=mask,
        moving_mask=mask,
        output_prefix=tmp_path / "moved_",
        warped_path=tmp_path / "warped.nii.gz",
    )

    args = captured["args"]
    assert args[args.index("--transform") + 1] == "SyN[0.15]"
    assert args[args.index("--convergence") + 1] == "200x200x100"
    assert args[args.index("--shrink-factors") + 1] == "3x2x1"
    assert args[args.index("--smoothing-sigmas") + 1] == "3x2x0vox"
    assert args[args.index("--interpolation") + 1] == "Linear"
    metric = args[args.index("--metric") + 1]
    assert metric.startswith("MI[")
    assert metric.endswith(",1.0,48,Random,0.666]")


def test_ants_syn_builds_one_mean_squares_metric_per_feature(monkeypatch, tmp_path):
    images = [
        ants.from_numpy(np.full((8, 9, 10), value, dtype=np.float32))
        for value in (1.0, 2.0, 3.0)
    ]
    mask = ants.from_numpy(np.ones((8, 9, 10), dtype=np.float32))
    cfg = _solver_cfg(metric_name="mean_squares")
    captured = {}

    def _registration(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr(
        ants_syn_module,
        "get_lib_fn",
        lambda name: _registration,
    )
    _run_ants_registration(
        solver_cfg=cfg.solver,
        fixed_images=images,
        moving_images=images,
        fixed_mask=mask,
        moving_mask=mask,
        output_prefix=tmp_path / "moved_",
        warped_path=tmp_path / "warped.nii.gz",
    )

    args = captured["args"]
    metrics = [args[index + 1] for index, arg in enumerate(args) if arg == "--metric"]
    assert len(metrics) == 3
    assert all(metric.startswith("MeanSquares[") for metric in metrics)
    assert all(metric.endswith(",0.1,1,Random,1.0]") for metric in metrics)


def test_ants_lps_warp_converts_to_xyz_voxel_displacement(tmp_path):
    shape = (12, 14, 16)
    warp_lps = np.zeros((*shape, 3), dtype=np.float32)
    warp_lps[..., 0] = 2.0
    warp_lps[..., 1] = 3.0
    warp_lps[..., 2] = 4.0
    warp_path = tmp_path / "warp.nii.gz"
    ants.image_write(
        ants.from_numpy(warp_lps, has_components=True),
        str(warp_path),
    )
    fixed_affine = torch.eye(4, dtype=torch.float64)
    moving_affine = torch.eye(4, dtype=torch.float64)
    moving_affine[:3, 3] = torch.tensor([1.0, 2.0, 3.0])

    displacement = _evaluator_displacement_from_ants_warp(
        warp_path,
        fixed_nifti_affine=fixed_affine,
        moving_nifti_affine=moving_affine,
    )

    expected = torch.empty_like(displacement)
    expected[0] = -3.0
    expected[1] = -5.0
    expected[2] = 1.0
    torch.testing.assert_close(displacement, expected, rtol=0.0, atol=1.0e-6)


@pytest.mark.parametrize("visualize", [False, True])
def test_modular_ants_syn_runs_through_compiled_python_binding(tmp_path, visualize):
    sample = _sample(tmp_path)
    solver = ANTsSyNSolver(
        registration_cfg=_solver_cfg(metric_name="mean_squares"),
        device="cpu",
    )

    solution = solver.register(
        metric=_IdentityFeatureMetric(),
        sample=sample,
        sample_dir=tmp_path if visualize else None,
    )

    assert tuple(solution["displacement"].shape) == (3, 24, 26, 28)
    assert torch.isfinite(solution["displacement"]).all()
    assert torch.isfinite(solution["warped_moving"]).all()
    torch.testing.assert_close(
        solution["warped_moving"],
        _warp_values(sample["moving"], solution["displacement"]),
        rtol=1.0e-4,
        atol=1.0e-4,
    )
    assert [row["step"] for row in solution["history"]] == [0, 1]
    assert [row["step"] for row in solution["debug_warped"]] == ([1] if visualize else [])


def test_ants_benchmark_configs_define_matched_three_arm_protocol():
    solver_cfg = OmegaConf.load("config/eval/registration/solver/ants_syn.yaml")
    anatomix_cfg = OmegaConf.load("config/eval/metric/anatomix.yaml")
    anatomix_arm = OmegaConf.load(
        "config/ablations/registration_benchmark/ants_anatomix.yaml"
    )

    assert solver_cfg.metric.name == "mi"
    assert solver_cfg.iterations == [200, 200, 100]
    assert solver_cfg.shrink_factors == [3, 2, 1]
    assert solver_cfg.smoothing_sigmas == [3, 2, 0]
    assert anatomix_cfg.name == "anatomix"
    assert anatomix_cfg.feature_scale == 0.1
    assert anatomix_cfg.mind.enabled
    assert anatomix_arm.eval.registration.metric.feature_scale == 1.0
    assert not anatomix_arm.eval.registration.metric.mind.enabled
    for arm in ("ants_mi", "ants_anatomix", "ants_sigmi"):
        assert Path(
            f"config/ablations/registration_benchmark/{arm}.yaml"
        ).is_file()
