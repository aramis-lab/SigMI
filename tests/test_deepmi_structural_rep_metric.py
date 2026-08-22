from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch
import torch.nn as nn

from eval.metrics.deepmi_structural_rep import DeepMIStructuralRepMetric
from eval.metrics.factory import build_metric
from eval.registration.mapping_utils import (
    axis_aligned_nifti_affine,
    mapping_values_and_mask,
    tensor_to_mapping,
)


CONFIG_DIR = Path(__file__).parents[1] / "config"


class RecordingDenseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.calls = []

    def encode(self, volumes, stride=1, pad=False):
        self.calls.append(
            {
                "volumes": volumes.detach().clone(),
                "stride": stride,
                "pad": pad,
            }
        )
        return self.scale * torch.cat([volumes, 1.0 - volumes], dim=1)


def _cfg(include_mind=False):
    return OmegaConf.create(
        {
            "name": "deepmi_structural_rep",
            "inference_dtype": "float32",
            "loss_scale": 1.0,
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
            "mind": {
                "enabled": include_mind,
                "radius": 1,
                "dilation": 2,
                "mask": {
                    "erosion_kernel_size": 3,
                    "erosion_threshold": 0.9,
                    "downsample_factor": 2,
                },
            },
        }
    )


def _mapping(values, mask=None):
    return tensor_to_mapping(
        image=values,
        mask=mask,
        nifti_affine=axis_aligned_nifti_affine(torch.ones(3)),
    )


def _preprocess(metric, values, role="fixed", mask=None):
    return metric.preprocess(
        _mapping(values, mask),
        role=role,
        mapping_filter=lambda image: image,
    )


def test_hydra_config_exposes_optional_mind_concatenation():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "eval/metric@eval.registration.metric=deepmi_structural_rep",
                "eval.registration.metric.mind.enabled=true",
            ],
        )

    metric_cfg = cfg.eval.registration.metric
    assert metric_cfg.name == "deepmi_structural_rep"
    assert metric_cfg.mind.enabled is True
    assert metric_cfg.inference_dtype == "bfloat16"


def test_factory_builds_structural_metric_and_freezes_checkpoint_model():
    model = RecordingDenseModel()

    metric = build_metric(_cfg(), model=model)

    assert isinstance(metric, DeepMIStructuralRepMetric)
    assert metric.model is model
    assert model.training is False
    assert model.scale.requires_grad is False


def test_preprocess_extracts_padded_normalized_features_once_at_full_size():
    model = RecordingDenseModel()
    metric = DeepMIStructuralRepMetric(_cfg(), model)
    fixed_values = torch.linspace(2.0, 6.0, 4 * 5 * 6).reshape(1, 1, 4, 5, 6)
    fixed_values.requires_grad_()
    moving_values = torch.flip(fixed_values, dims=(4,))

    fixed = _preprocess(metric, fixed_values, role="fixed")
    moving = _preprocess(metric, moving_values, role="moving")
    fixed_features, fixed_mask = mapping_values_and_mask(fixed)

    assert len(model.calls) == 2
    assert model.calls[0]["stride"] == 1
    assert model.calls[0]["pad"] is True
    assert model.calls[0]["volumes"].shape == fixed_values.shape
    assert model.calls[0]["volumes"].amin() == 0.0
    assert model.calls[0]["volumes"].amax() == 1.0
    assert fixed_features.shape == (1, 2, 4, 5, 6)
    assert fixed_features.requires_grad is False
    torch.testing.assert_close(
        torch.linalg.vector_norm(fixed_features, dim=1),
        torch.ones_like(fixed_mask[:, 0], dtype=fixed_features.dtype),
    )

    metric.initialize_pair(fixed, moving)
    metric.initialize_fixed_cache(fixed)
    first_loss = metric.loss(fixed, moving)
    second_loss = metric.loss(fixed, moving)

    assert len(model.calls) == 2
    torch.testing.assert_close(first_loss, second_loss)


def test_mind_concat_uses_one_shared_scale_for_the_initial_pair(monkeypatch):
    calls = []

    def constant_mind(image, radius, dilation, device):
        calls.append((image.detach().clone(), radius, dilation, device))
        first_channel = 3.0 if len(calls) == 1 else 6.0
        second_channel = 4.0 if len(calls) == 1 else 8.0
        return torch.cat(
            [
                torch.full_like(image, first_channel),
                torch.full_like(image, second_channel),
            ],
            dim=1,
        )

    monkeypatch.setattr(
        "eval.metrics.deepmi_structural_rep.MINDSSC",
        constant_mind,
    )
    model = RecordingDenseModel()
    metric = DeepMIStructuralRepMetric(_cfg(include_mind=True), model)
    values = torch.linspace(0.0, 1.0, 6**3).reshape(1, 1, 6, 6, 6)
    mask = torch.ones_like(values, dtype=torch.bool)
    mask[..., 0, 0, 0] = False

    fixed = _preprocess(metric, values, role="fixed", mask=mask)
    moving = _preprocess(metric, values.flip(4), role="moving", mask=mask)
    fixed_features, prepared_mask = mapping_values_and_mask(fixed)
    moving_features, _ = mapping_values_and_mask(moving)

    assert len(calls) == 2
    assert calls[0][1:3] == (1, 2)
    assert metric.preprocess_spatial_multiple == 2
    assert fixed_features.shape == (1, 4, 6, 6, 6)
    torch.testing.assert_close(
        torch.linalg.vector_norm(fixed_features[:, :2], dim=1)[prepared_mask[:, 0]],
        torch.full((prepared_mask.sum(),), 5.0),
    )
    torch.testing.assert_close(
        torch.linalg.vector_norm(fixed_features[:, 2:], dim=1)[prepared_mask[:, 0]],
        torch.ones(prepared_mask.sum()),
    )
    metric.initialize_pair(fixed, moving)
    scaled_fixed = metric._scale_feature_values(fixed_features)
    scaled_moving = metric._scale_feature_values(moving_features)

    expected_scale = torch.tensor(62.5).sqrt()
    torch.testing.assert_close(metric.feature_scale, expected_scale)
    torch.testing.assert_close(
        torch.linalg.vector_norm(scaled_fixed[:, 2:], dim=1)[prepared_mask[:, 0]],
        torch.full((prepared_mask.sum(),), expected_scale),
    )
    torch.testing.assert_close(
        torch.linalg.vector_norm(scaled_moving[:, 2:], dim=1)[prepared_mask[:, 0]],
        torch.full((prepared_mask.sum(),), expected_scale),
    )
    assert fixed_features[..., 0, 0, 0].eq(0.0).all()


def test_normalized_feature_l2_has_reverse_cosine_ordering():
    metric = DeepMIStructuralRepMetric(_cfg(), RecordingDenseModel())
    fixed = _mapping(torch.tensor([1.0, 0.0]).reshape(1, 2, 1, 1, 1))
    aligned = _mapping(torch.tensor([1.0, 0.0]).reshape(1, 2, 1, 1, 1))
    orthogonal = _mapping(torch.tensor([0.0, 1.0]).reshape(1, 2, 1, 1, 1))
    opposite = _mapping(torch.tensor([-1.0, 0.0]).reshape(1, 2, 1, 1, 1))

    aligned_loss = metric.loss(fixed, aligned)
    orthogonal_loss = metric.loss(fixed, orthogonal)
    opposite_loss = metric.loss(fixed, opposite)

    torch.testing.assert_close(aligned_loss, torch.tensor(0.0))
    torch.testing.assert_close(orthogonal_loss, torch.tensor(1.0))
    torch.testing.assert_close(opposite_loss, torch.tensor(2.0))
    assert aligned_loss < orthogonal_loss < opposite_loss
