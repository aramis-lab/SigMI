from pathlib import Path

import torch
from omegaconf import OmegaConf

from train.ellipsoidal_masks import (
    EllipsoidParameters,
    RandomEllipsoidalMaskingd,
    cubic_deformation_basis,
    ellipsoid_level_sets,
    ellipsoid_masks,
    normalized_patch_grid,
    sample_ellipsoid_parameters,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    return OmegaConf.load(REPO_ROOT / "config/train/data/default.yaml").train_aug.masking


def _parameter_kwargs(cfg):
    return {
        "normal_radius_min": cfg.radii.normal_min,
        "normal_radius_max": cfg.radii.normal_max,
        "tangent_radius_min": cfg.radii.tangent_min,
        "tangent_radius_max": cfg.radii.tangent_max,
        "radius_power": cfg.radii.power,
        "anchor_scale_min": cfg.anchor.scale_min,
        "anchor_scale_max": cfg.anchor.scale_max,
        "anchor_scale_power": cfg.anchor.scale_power,
        "anchor_radius_coupling": cfg.anchor.radius_coupling,
        "deformation_amplitude_min": cfg.nonlinear_deformation.amplitude_min,
        "deformation_amplitude_max": cfg.nonlinear_deformation.amplitude_max,
        "deformation_amplitude_power": cfg.nonlinear_deformation.amplitude_power,
    }


def _batch(batch_size, spatial_shape=(16, 16, 16)):
    return [
        {
            "c1": torch.ones((1, *spatial_shape), dtype=torch.float32),
            "c2": torch.ones((1, *spatial_shape), dtype=torch.float32),
        }
        for _ in range(batch_size)
    ]


def _masking_transform(prob, same_both, one, different_both):
    cfg = _cfg()
    cfg.prob = prob
    cfg.scenario_probabilities.same_both = same_both
    cfg.scenario_probabilities.one = one
    cfg.scenario_probabilities.different_both = different_both
    return RandomEllipsoidalMaskingd(
        keys=["c1", "c2"],
        spatial_shape=(16, 16, 16),
        prob=cfg.prob,
        same_mask_probability=cfg.scenario_probabilities.same_both,
        one_sided_mask_probability=cfg.scenario_probabilities.one,
        different_masks_probability=(
            cfg.scenario_probabilities.different_both
        ),
        fill_value=cfg.fill_value,
        minimum_intersection_fraction=cfg.minimum_intersection_fraction,
        max_resample_attempts=cfg.max_resample_attempts,
        **_parameter_kwargs(cfg),
    )


def test_normalized_patch_grid_spans_every_axis():
    grid = normalized_patch_grid(
        spatial_shape=(3, 4, 5),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert grid.shape == (3, 4, 5, 3)
    assert torch.equal(grid[0, :, :, 0], torch.full((4, 5), -1.0))
    assert torch.equal(grid[-1, :, :, 0], torch.full((4, 5), 1.0))
    assert torch.equal(grid[:, 0, :, 1], torch.full((3, 5), -1.0))
    assert torch.equal(grid[:, -1, :, 1], torch.full((3, 5), 1.0))
    assert torch.equal(grid[:, :, 0, 2], torch.full((3, 4), -1.0))
    assert torch.equal(grid[:, :, -1, 2], torch.full((3, 4), 1.0))


def test_identity_ellipsoid_matches_unit_sphere():
    grid = normalized_patch_grid(
        spatial_shape=(3, 3, 3),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    parameters = EllipsoidParameters(
        anchor=torch.tensor([[1.0, 0.0, 0.0]]),
        center=torch.zeros((1, 3)),
        rotation=torch.eye(3)[None],
        radii=torch.ones((1, 3)),
        deformation_weights=torch.zeros((1, 16, 3)),
    )

    deformation_basis = cubic_deformation_basis(grid)
    values = ellipsoid_level_sets(grid, deformation_basis, parameters)
    mask = ellipsoid_masks(grid, deformation_basis, parameters)

    assert values.shape == (1, 3, 3, 3)
    assert values[0, 1, 1, 1] == 0.0
    assert values[0, 0, 0, 0] == 3.0
    assert mask.sum() == 7


def test_sampled_parameters_are_orthonormal_and_positive():
    parameters = sample_ellipsoid_parameters(
        n_masks=32,
        **_parameter_kwargs(_cfg()),
        generator=torch.Generator().manual_seed(12),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    identities = torch.eye(3)[None].expand(32, -1, -1)

    assert torch.allclose(
        parameters.rotation.transpose(1, 2) @ parameters.rotation,
        identities,
        atol=1e-6,
    )
    assert (parameters.radii > 0.0).all()
    assert (parameters.deformation_weights.square().sum(dim=(1, 2)) > 0.0).all()
    anchor_displacement = torch.einsum(
        "tf,tfc->tc",
        cubic_deformation_basis(parameters.anchor),
        parameters.deformation_weights,
    )
    shifted = parameters.anchor + anchor_displacement - parameters.center
    local = torch.einsum("tc,tcd->td", shifted, parameters.rotation)
    anchor_level = (local / parameters.radii).square().sum(dim=1)
    assert torch.allclose(anchor_level, torch.ones(32), atol=1e-6)


def test_cubic_deformation_changes_the_boundary():
    grid = normalized_patch_grid(
        spatial_shape=(17, 17, 17),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    deformation_basis = cubic_deformation_basis(grid)
    deformation_weights = torch.zeros((1, 16, 3))
    deformed_weights = deformation_weights.clone()
    deformed_weights[0, 0, 0] = 0.3
    common = {
        "anchor": torch.tensor([[0.8, 0.0, 0.0]]),
        "center": torch.zeros((1, 3)),
        "rotation": torch.eye(3)[None],
        "radii": torch.full((1, 3), 0.8),
    }
    undeformed = EllipsoidParameters(
        deformation_weights=deformation_weights,
        **common,
    )
    deformed = EllipsoidParameters(
        deformation_weights=deformed_weights,
        **common,
    )

    undeformed_mask = ellipsoid_masks(grid, deformation_basis, undeformed)
    deformed_mask = ellipsoid_masks(grid, deformation_basis, deformed)

    assert not torch.equal(undeformed_mask, deformed_mask)


def test_sampled_masks_are_reproducible_and_partial():
    grid = normalized_patch_grid(
        spatial_shape=(32, 32, 32),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    kwargs = {
        "n_masks": 64,
        **_parameter_kwargs(_cfg()),
        "device": torch.device("cpu"),
        "dtype": torch.float32,
    }
    first_parameters = sample_ellipsoid_parameters(
        generator=torch.Generator().manual_seed(4),
        **kwargs,
    )
    second_parameters = sample_ellipsoid_parameters(
        generator=torch.Generator().manual_seed(4),
        **kwargs,
    )
    deformation_basis = cubic_deformation_basis(grid)
    first = ellipsoid_masks(grid, deformation_basis, first_parameters)
    second = ellipsoid_masks(grid, deformation_basis, second_parameters)
    fractions = first.float().mean(dim=(1, 2, 3))

    assert first.dtype == torch.bool
    assert first.shape == (64, 32, 32, 32)
    assert torch.equal(first, second)
    assert (fractions > 0.0).all()
    assert (fractions < 1.0).all()


def test_batch_masking_probability_zero_keeps_both_images_clean():
    transform = _masking_transform(0.0, 1 / 3, 1 / 3, 1 / 3)
    transformed = [transform(sample) for sample in _batch(4)]

    for sample in transformed:
        assert torch.all(sample["c1"] == 1.0)
        assert torch.all(sample["c2"] == 1.0)
        assert sample["mask_scenario"] == -1
        assert sample["mask_applied_to"] == 0
        assert sample["mask_intersection_fraction"] == 1.0


def test_batch_masking_can_apply_the_same_mask_to_both_images():
    transform = _masking_transform(1.0, 1.0, 0.0, 0.0)
    transform.set_random_state(seed=1)
    transformed = [transform(sample) for sample in _batch(8)]

    for sample in transformed:
        assert torch.equal(sample["c1"], sample["c2"])
        assert torch.any(sample["c1"] == 0.0)
        assert sample["mask_scenario"] == 0
        assert sample["mask_applied_to"] == 3
        assert (
            sample["mask_intersection_fraction"]
            >= transform.minimum_intersection_fraction
        )


def test_batch_masking_can_mask_exactly_one_random_side():
    transform = _masking_transform(1.0, 0.0, 1.0, 0.0)
    transform.set_random_state(seed=2)
    transformed = [transform(sample) for sample in _batch(32)]
    applied_to = []

    for sample in transformed:
        c1_changed = torch.any(sample["c1"] == 0.0)
        c2_changed = torch.any(sample["c2"] == 0.0)
        assert bool(c1_changed) != bool(c2_changed)
        assert sample["mask_scenario"] == 1
        applied_to.append(int(sample["mask_applied_to"]))

    assert set(applied_to) == {1, 2}


def test_batch_masking_can_apply_different_masks_with_minimum_intersection():
    transform = _masking_transform(1.0, 0.0, 0.0, 1.0)
    transform.set_random_state(seed=3)
    transformed = [transform(sample) for sample in _batch(8)]

    for sample in transformed:
        assert not torch.equal(sample["c1"], sample["c2"])
        assert sample["mask_scenario"] == 2
        assert sample["mask_applied_to"] == 3
        assert (
            sample["mask_intersection_fraction"]
            >= transform.minimum_intersection_fraction
        )
