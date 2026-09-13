import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from eval.metrics.exceptions import EmptyMetricOverlapError
from eval.registration.mapping_utils import (
    axis_aligned_nifti_affine,
    mapping_values_and_mask,
    shift_with_zeros,
    tensor_to_mapping,
)
from eval.metrics.sigmi import (
    SigMIMetric,
    _valid_encoding_geometry,
)
from eval.metrics.factory import build_encoded_metric, build_metric
from eval.metrics.interface import EncodedMetric


class DenseSiglipModel(nn.Module):
    receptive_field = 33

    def __init__(self, receptive_field=33):
        super().__init__()
        self.receptive_field = receptive_field
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.encoded_inputs = []
        self.encoded_strides = []

    def encode(self, volumes, stride=1, pad=False):
        assert pad is False
        self.encoded_inputs.append(volumes.detach().clone())
        self.encoded_strides.append(stride)
        radius = self.receptive_field // 2
        centers = (
            volumes
            if radius == 0
            else volumes[
                ...,
                radius:-radius,
                radius:-radius,
                radius:-radius,
            ]
        )
        features = self.scale * torch.cat([centers, 1.0 - centers], dim=1)
        return features[..., ::stride, ::stride, ::stride]

    def logit(self, fixed_features, moving_features):
        fixed_features = F.normalize(fixed_features, dim=1)
        moving_features = F.normalize(moving_features, dim=1)
        dot_product = (fixed_features * moving_features).sum(dim=1, keepdim=True)
        return 2.0 * dot_product - 1.0

    def pmi(self, logits):
        return logits + 0.25


def _mapping(values, mask=None):
    return tensor_to_mapping(
        image=values,
        mask=mask,
        nifti_affine=axis_aligned_nifti_affine(torch.ones(3)),
    )


def _sigmi_cfg(
    stride=1,
    cost_volume="negative_pmi",
    inference_dtype="float32",
    memory_efficient_stride=2,
):
    return OmegaConf.create(
        {
            "name": "sigmi",
            "stride": stride,
            "cost_volume": cost_volume,
            "inference_dtype": inference_dtype,
            "memory_efficient_stride": memory_efficient_stride,
        }
    )


class ConvolutionalSiglipModel(DenseSiglipModel):
    receptive_field = 1

    def __init__(self):
        super().__init__(receptive_field=1)
        self.encoder = nn.Conv3d(1, 2, kernel_size=1)

    def encode(self, volumes, stride=1, pad=False):
        assert pad is False
        self.encoded_inputs.append(volumes.detach().clone())
        self.encoded_strides.append(stride)
        features = self.encoder(volumes)
        return features[..., ::stride, ::stride, ::stride]


def test_factory_builds_dense_sigmi_directly_from_the_checkpoint_model():
    model = DenseSiglipModel()

    metric_cfg = _sigmi_cfg(stride=4)
    metric = build_metric(metric_cfg, model)

    assert isinstance(metric, SigMIMetric)
    assert metric.model is model
    assert metric.stride == 4
    assert metric.cost_volume_kind == "negative_pmi"
    assert metric.inference_dtype == "float32"


def test_sigmi_encoder_uses_channels_last_3d_layout():
    model = ConvolutionalSiglipModel()
    model.encoder = nn.Sequential(model.encoder, nn.Conv3d(2, 2, kernel_size=3))
    model.receptive_field = 3
    metric = SigMIMetric(_sigmi_cfg(), model)

    weight = model.encoder[1].weight
    assert weight.is_contiguous(memory_format=torch.channels_last_3d)
    assert not weight.is_contiguous()
    output = metric.encode(torch.rand(1, 1, 7, 9, 11))

    assert model.encoded_inputs[-1].is_contiguous(
        memory_format=torch.channels_last_3d,
    )
    assert output.shape == (1, 2, 5, 7, 9)


def test_memory_efficient_loss_uses_its_own_stride():
    torch.manual_seed(23)
    model = DenseSiglipModel(receptive_field=1)
    fixed = torch.rand(1, 1, 7, 9, 11)
    moving = torch.rand_like(fixed)
    mask = torch.ones_like(fixed, dtype=torch.bool)

    def evaluate(stride, memory_efficient):
        metric = SigMIMetric(_sigmi_cfg(
            stride=stride, memory_efficient_stride=2,
        ), model)
        metric.memory_efficient_backward = memory_efficient
        inputs = [fixed.clone().requires_grad_(), moving.clone().requires_grad_()]
        start = len(model.encoded_strides)
        loss = metric.loss(_mapping(inputs[0], mask), _mapping(inputs[1], mask))
        gradients = torch.autograd.grad(loss, inputs)
        return loss.detach(), gradients, model.encoded_strides[start:]

    _, _, normal_strides = evaluate(stride=1, memory_efficient=False)
    direct_loss, direct_gradients, direct_strides = evaluate(
        stride=2, memory_efficient=False,
    )
    efficient_loss, efficient_gradients, efficient_strides = evaluate(
        stride=1, memory_efficient=True,
    )

    assert normal_strides == [1, 1]
    assert direct_strides == [2, 2]
    assert efficient_strides == [2, 2, 2]
    torch.testing.assert_close(efficient_loss, direct_loss, rtol=0, atol=0)
    for efficient, direct in zip(efficient_gradients, direct_gradients):
        torch.testing.assert_close(efficient, direct, rtol=0, atol=0)


def test_factory_builds_sigmi_as_an_encoded_metric():
    metric = build_encoded_metric(_sigmi_cfg(), DenseSiglipModel())

    assert isinstance(metric, EncodedMetric)


def test_public_encode_pads_small_volumes_and_compare_returns_mean_pmi():
    model = DenseSiglipModel()
    metric = SigMIMetric(_sigmi_cfg(), model)
    zeros = torch.zeros((2, 1, 32, 32, 32))
    comparisons = torch.stack(
        [
            torch.zeros((1, 32, 32, 32)),
            torch.ones((1, 32, 32, 32)),
        ]
    )

    first_encodings = metric.encode(zeros)
    second_encodings = metric.encode(comparisons)
    scores = metric.compare(first_encodings, second_encodings)

    assert model.encoded_inputs[0].shape == (2, 1, 33, 33, 33)
    assert first_encodings.shape == (2, 2, 1, 1, 1)
    torch.testing.assert_close(scores, torch.tensor([1.25, -0.75]))


def test_bfloat16_inference_keeps_pmi_and_input_gradients_in_float32():
    model = ConvolutionalSiglipModel()
    metric = SigMIMetric(
        _sigmi_cfg(inference_dtype="bfloat16"),
        model,
    )
    first = torch.rand((1, 1, 3, 3, 3), requires_grad=True)
    second = torch.rand((1, 1, 3, 3, 3), requires_grad=True)

    first_features = metric.encode(first)
    second_features = metric.encode(second)
    score = metric.compare(first_features, second_features).sum()
    score.backward()

    assert first_features.dtype == torch.bfloat16
    assert second_features.dtype == torch.bfloat16
    assert score.dtype == torch.float32
    assert first.grad is not None
    assert second.grad is not None
    assert first.grad.dtype == torch.float32
    assert second.grad.dtype == torch.float32
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_sigmi_rejects_unknown_inference_dtype():
    with pytest.raises(AssertionError, match="float32 or bfloat16"):
        SigMIMetric(_sigmi_cfg(inference_dtype="float16"), DenseSiglipModel())


def test_valid_encoding_geometry_handles_mixed_axis_sizes():
    padding, feature_shape, input_start = _valid_encoding_geometry(
        (31, 33, 35),
        receptive_field=33,
        stride=1,
    )

    assert padding == (0, 0, 0, 0, 1, 1)
    assert feature_shape == (1, 1, 3)
    assert input_start == (15, 16, 16)


def test_valid_encoding_geometry_supports_non_power_of_two_stride():
    padding, feature_shape, input_start = _valid_encoding_geometry(
        (41, 42, 43),
        receptive_field=33,
        stride=3,
    )

    assert padding == (0, 0, 0, 0, 0, 0)
    assert feature_shape == (3, 4, 4)
    assert input_start == (16, 16, 16)


def test_fixed_cache_encodes_one_unmasked_volume_then_masks_dense_features():
    model = DenseSiglipModel()
    metric = SigMIMetric(_sigmi_cfg(), model)
    values = torch.arange(35**3, dtype=torch.float32).reshape(1, 1, 35, 35, 35)
    mask = torch.ones_like(values, dtype=torch.bool)
    mask[:, :, 17, 17, 17] = False
    mapping = _mapping(values, mask)

    def require_unmasked_filter_input(filter_input):
        _, filter_mask = mapping_values_and_mask(filter_input)
        assert filter_mask.all()
        return filter_input

    prepared = metric.preprocess(
        mapping,
        role="fixed",
        mapping_filter=require_unmasked_filter_input,
    )
    prepared_values, prepared_mask = mapping_values_and_mask(prepared)

    assert model.encoded_inputs == []
    torch.testing.assert_close(prepared_values, values / values.max())
    assert torch.equal(prepared_mask, mask)

    metric.initialize_fixed_cache(prepared)
    features = metric.fixed_cache[0]
    feature_values, feature_mask = mapping_values_and_mask(features)

    assert len(model.encoded_inputs) == 1
    assert model.encoded_inputs[0].shape == values.shape
    torch.testing.assert_close(
        model.encoded_inputs[0][~mask],
        (values / values.max())[~mask],
    )
    assert feature_values.shape == (1, 2, 3, 3, 3)
    assert feature_values[:, :, 1, 1, 1].eq(0.0).all()
    assert torch.equal(feature_mask, mask[..., 16:-16, 16:-16, 16:-16])
    first_feature_coordinate = (
        features.coordinate_system.grid.generate_values()[0, :, 0, 0, 0]
    )
    torch.testing.assert_close(first_feature_coordinate, torch.full((3,), 16.0))
    assert model.scale.requires_grad is False


def test_encoding_pads_an_undersized_volume_to_one_receptive_field():
    model = DenseSiglipModel()
    metric = SigMIMetric(_sigmi_cfg(), model)
    values = torch.arange(32**3, dtype=torch.float32).reshape(1, 1, 32, 32, 32)
    mask = torch.ones_like(values, dtype=torch.bool)
    mask[:, :, 16, 16, 16] = False

    prepared = metric.preprocess(
        _mapping(values, mask),
        role="moving",
        mapping_filter=lambda image: image,
    )
    metric.initialize_fixed_cache(prepared)
    features = metric.fixed_cache[0]
    feature_values, feature_mask = mapping_values_and_mask(features)

    assert model.encoded_inputs[0].shape == (1, 1, 33, 33, 33)
    torch.testing.assert_close(
        model.encoded_inputs[0][..., :32, :32, :32],
        values / values.max(),
    )
    assert model.encoded_inputs[0][..., -1, :, :].eq(0.0).all()
    assert model.encoded_inputs[0][..., :, -1, :].eq(0.0).all()
    assert model.encoded_inputs[0][..., :, :, -1].eq(0.0).all()
    assert feature_values.shape == (1, 2, 1, 1, 1)
    assert feature_values.eq(0.0).all()
    assert feature_mask.eq(False).all()
    feature_coordinate = (
        features.coordinate_system.grid.generate_values()[0, :, 0, 0, 0]
    )
    torch.testing.assert_close(feature_coordinate, torch.full((3,), 16.0))


def test_stride_three_masks_features_on_the_stride_three_coordinate_grid():
    model = DenseSiglipModel()
    metric = SigMIMetric(_sigmi_cfg(stride=3), model)
    values = torch.arange(
        41 * 42 * 43,
        dtype=torch.float32,
    ).reshape(1, 1, 41, 42, 43)
    mask = torch.ones_like(values, dtype=torch.bool)
    mask[:, :, 19, 16, 16] = False
    mapping = _mapping(values, mask)

    metric.initialize_fixed_cache(mapping)
    features = metric.fixed_cache[0]
    feature_values, feature_mask = mapping_values_and_mask(features)
    coordinates = features.coordinate_system.grid.generate_values()

    assert model.encoded_strides == [3]
    assert feature_values.shape == (1, 2, 3, 4, 4)
    assert feature_mask.shape == (1, 1, 3, 4, 4)
    assert feature_mask[0, 0, 1, 0, 0].item() is False
    torch.testing.assert_close(
        coordinates[0, :, 0, 0, 0],
        torch.tensor([16.0, 16.0, 16.0]),
    )
    torch.testing.assert_close(
        coordinates[0, :, 1, 0, 0],
        torch.tensor([19.0, 16.0, 16.0]),
    )


def test_loss_is_negative_mean_pmi_over_the_valid_voxel_intersection():
    metric = SigMIMetric(
        _sigmi_cfg(),
        DenseSiglipModel(receptive_field=1),
    )
    fixed = torch.zeros((1, 1, 2, 2, 2))
    moving = fixed.clone()
    moving[:, :, 1, 1, 1] = 1.0
    fixed_mask = torch.ones((1, 1, 2, 2, 2), dtype=torch.bool)
    moving_mask = fixed_mask.clone()
    moving_mask[:, :, 1, 1, 1] = False

    fixed_mapping = _mapping(fixed, fixed_mask)
    metric.initialize_fixed_cache(fixed_mapping)
    loss = metric.loss(
        fixed_mapping,
        _mapping(moving, moving_mask),
    )

    torch.testing.assert_close(loss, torch.tensor(-1.25))


def test_loss_reports_empty_feature_overlap_as_invalid_registration():
    metric = SigMIMetric(
        _sigmi_cfg(),
        DenseSiglipModel(receptive_field=1),
    )
    values = torch.zeros((1, 1, 2, 2, 2))
    fixed_mask = torch.ones((1, 1, 2, 2, 2), dtype=torch.bool)
    empty_mask = torch.zeros_like(fixed_mask)

    metric.initialize_fixed_cache(_mapping(values, fixed_mask))
    with pytest.raises(
        EmptyMetricOverlapError,
        match="sigmi requires nonempty feature overlap",
    ):
        metric.loss(
            _mapping(values, fixed_mask),
            _mapping(values, empty_mask),
        )


def test_loss_reencodes_warped_image_and_differentiates_it():
    model = DenseSiglipModel(receptive_field=1)
    metric = SigMIMetric(_sigmi_cfg(), model)
    fixed = torch.full((1, 1, 2, 2, 2), 0.25)
    moving_values = torch.full((1, 1, 2, 2, 2), 0.75)
    moving = moving_values.requires_grad_()
    mask = torch.ones((1, 1, 2, 2, 2), dtype=torch.bool)
    mask[:, :, 1, 1, 1] = False

    fixed_mapping = _mapping(fixed, mask)
    metric.initialize_fixed_cache(fixed_mapping)
    assert len(model.encoded_inputs) == 1

    loss = metric.loss(
        fixed_mapping,
        _mapping(moving, mask),
        cache_key=0,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert len(model.encoded_inputs) == 2
    torch.testing.assert_close(model.encoded_inputs[-1], moving.detach())
    assert moving.grad is not None
    expanded_mask = mask.expand_as(moving)
    assert moving.grad[expanded_mask].abs().sum() > 0
    assert moving.grad[~expanded_mask].eq(0.0).all()


def test_dense_cost_volume_prefers_the_known_feature_displacement():
    metric = SigMIMetric(
        _sigmi_cfg(stride=4),
        DenseSiglipModel(receptive_field=1),
    )
    fixed = torch.rand(
        (1, 1, 4, 4, 4),
        generator=torch.Generator().manual_seed(17),
    )
    moving = shift_with_zeros(fixed, (0, 0, 2))
    mask = torch.ones((1, 1, 4, 4, 4), dtype=torch.bool)
    displacement_mesh = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ]
    )

    costs = metric.cost_volume(
        direction_index=0,
        fixed=_mapping(fixed, mask),
        moving=_mapping(moving, mask),
        displacement_mesh=displacement_mesh,
        sampling_spacing=2,
    )

    assert costs.shape == (2, 2, 2, 2)
    assert costs[1, :, :, 0].mean() < costs[0, :, :, 0].mean()


def test_dense_cost_volume_can_use_negative_softmax_pmi():
    fixed = torch.rand(
        (1, 1, 4, 4, 4),
        generator=torch.Generator().manual_seed(19),
    )
    moving = shift_with_zeros(fixed, (0, 0, 2))
    mask = torch.ones_like(fixed, dtype=torch.bool)
    displacement_mesh = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ]
    )
    inputs = {
        "direction_index": 0,
        "fixed": _mapping(fixed, mask),
        "moving": _mapping(moving, mask),
        "displacement_mesh": displacement_mesh,
        "sampling_spacing": 2,
    }

    negative_pmi = SigMIMetric(
        _sigmi_cfg(cost_volume="negative_pmi"),
        DenseSiglipModel(receptive_field=1),
    ).cost_volume(**inputs)
    negative_softmax_pmi = SigMIMetric(
        _sigmi_cfg(cost_volume="negative_softmax_pmi"),
        DenseSiglipModel(receptive_field=1),
    ).cost_volume(**inputs)

    torch.testing.assert_close(
        negative_softmax_pmi,
        -F.softmax(-negative_pmi, dim=0),
    )
    torch.testing.assert_close(
        negative_softmax_pmi.sum(dim=0),
        -torch.ones_like(negative_softmax_pmi[0]),
    )


def test_dense_cost_volume_pads_valid_features_to_the_full_image_grid():
    model = DenseSiglipModel(receptive_field=3)
    metric = SigMIMetric(_sigmi_cfg(stride=4), model)
    fixed = torch.rand(
        (1, 1, 6, 6, 6),
        generator=torch.Generator().manual_seed(18),
    )
    mask = torch.ones_like(fixed, dtype=torch.bool)

    costs = metric.cost_volume(
        direction_index=0,
        fixed=_mapping(fixed, mask),
        moving=_mapping(fixed.clone(), mask),
        displacement_mesh=torch.zeros((3, 1)),
        sampling_spacing=2,
    )

    assert costs.shape == (1, 3, 3, 3)
    assert costs[0, 1, 1, 1] < 0
    assert model.encoded_strides == [1, 1]


def test_direct_loss_reencodes_both_inputs_without_initialization():
    model = DenseSiglipModel(receptive_field=1)
    metric = SigMIMetric(_sigmi_cfg(), model)
    for value in (0.25, 0.4):
        fixed = torch.full((1, 1, 2, 2, 2), value, requires_grad=True)
        moving = torch.full((1, 1, 2, 2, 2), 0.75, requires_grad=True)
        loss = metric.loss(_mapping(fixed), _mapping(moving))
        gradients = torch.autograd.grad(loss, (fixed, moving))
        assert all(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in gradients)
        assert metric.fixed_cache == {}
    assert len(model.encoded_inputs) == 4
    torch.testing.assert_close(model.encoded_inputs[-2], fixed.detach())


def test_sigmi_loads_checkpoint_from_metric_config(tmp_path, monkeypatch):
    checkpoint = tmp_path / "last-100000.ckpt"
    checkpoint.touch()
    cfg = _sigmi_cfg(stride=4)
    cfg.checkpoint_dir = str(tmp_path)
    cfg.checkpoint_glob = "last-*.ckpt"
    cfg.snapshot_dir = str(tmp_path / "snapshot")
    cfg.config_path = str(tmp_path / "config.yaml")
    model = DenseSiglipModel()
    calls = []

    def load_model(**kwargs):
        calls.append(kwargs)
        return model

    monkeypatch.setattr("eval.metrics.sigmi.load_discriminator_from_snapshot", load_model)
    metric = build_metric(cfg, model=None)
    assert metric.model is model
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert calls == [{
        "snapshot_path": tmp_path / "snapshot",
        "checkpoint_path": checkpoint,
        "config_path": tmp_path / "config.yaml",
    }]


@pytest.mark.parametrize("matches", [0, 2])
def test_sigmi_checkpoint_glob_requires_one_match(tmp_path, matches):
    cfg = _sigmi_cfg()
    cfg.checkpoint_dir = str(tmp_path)
    cfg.checkpoint_glob = "last-*.ckpt"
    for index in range(matches):
        (tmp_path / f"last-{index}.ckpt").touch()
    with pytest.raises(AssertionError, match="one match"):
        build_metric(cfg, model=None)
