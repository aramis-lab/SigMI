from omegaconf import OmegaConf
import torch
import torch.nn as nn

from eval.registration.metrics import (
    DeepMIMetric,
    GlobalMutualInformationMetric,
    build_metric,
)
from eval.registration.metrics.gmi import _clamp_unit_range
from eval.registration.metrics.interface import RegistrationMetric
from eval.registration.metrics.locor import LocorMetric
from eval.registration.metrics.ssd import SSDMetric
from eval.registration.solvers.locor import _active_direction_items


def _gmi_cfg(channel_mode="first"):
    return OmegaConf.create(
        {
            "eval": {
                "registration": {
                    "metric": {
                        "name": "gmi",
                        "requires_checkpoint": False,
                        "channel_mode": channel_mode,
                        "kernel_type": "gaussian",
                        "num_bins": 23,
                        "sigma_ratio": 0.5,
                        "smooth_nr": 1e-7,
                        "smooth_dr": 1e-7,
                    }
                }
            }
        }
    )


def _deepmi_sliding_window_cfg(channel_mode="first", embedding_score="cosine"):
    return OmegaConf.create(
        {
            "eval": {
                "registration": {
                    "metric": {
                        "name": "deepmi",
                        "requires_checkpoint": True,
                        "channel_mode": channel_mode,
                        "patch_size": [2, 2, 2],
                        "loss_mode": "sliding_window",
                        "embedding_score": embedding_score,
                        "sliding_window": {
                            "stride": [1, 1, 1],
                            "include_edge_patches": True,
                            "batch_size": 4,
                        },
                    }
                }
            },
        }
    )


def _ssd_cfg(channel_mode="first"):
    return OmegaConf.create(
        {
            "eval": {
                "registration": {
                    "metric": {
                        "name": "ssd",
                        "requires_checkpoint": False,
                        "channel_mode": channel_mode,
                    }
                }
            }
        }
    )


class CountingEmbeddingModel(nn.Module):
    architecture = "siglip"

    def __init__(self):
        super().__init__()
        self.encode_batch_sizes = []

    def encode(self, imgs):
        self.encode_batch_sizes.append(int(imgs.shape[0]))
        flat = imgs.flatten(1)
        mean = flat.mean(dim=1)
        energy = flat.square().mean(dim=1)
        return torch.stack([mean, energy], dim=1)

    def encode_multiple(self, multiple_imgs):
        all_imgs = torch.cat(multiple_imgs, dim=0)
        all_emb = self.encode(all_imgs)
        batch_size = multiple_imgs[0].shape[0]
        return all_emb.split(batch_size, dim=0)


class PairedChannelModel(nn.Module):
    architecture = "paired_channel"


class MLPHeadModel(CountingEmbeddingModel):
    architecture = "mlp_head"


class CalibratedSiglipModel(CountingEmbeddingModel):
    def __init__(self):
        super().__init__()
        self.discriminate_calls = 0

    def discriminate(self, fixed_emb, moving_emb):
        self.discriminate_calls += 1
        fixed_emb = torch.nn.functional.normalize(fixed_emb, dim=1)
        moving_emb = torch.nn.functional.normalize(moving_emb, dim=1)
        cosine = (fixed_emb * moving_emb).sum(dim=1, keepdim=True)
        return torch.sigmoid(4.0 * cosine - 1.25)


class SampledMapping:
    def __init__(self, values, mask):
        self.values = values
        self.mask = mask

    def sample(self):
        return self

    def generate(self):
        return self.values, self.mask


class RecordingMetric(RegistrationMetric):
    def __init__(self):
        self.input_shape = None

    def loss(self, fixed, warped_moving):
        self.input_shape = fixed.shape
        return (warped_moving - fixed).square().mean()


def test_registration_metric_factory_builds_gmi():
    metric = build_metric(_gmi_cfg(), model=None)
    assert isinstance(metric, GlobalMutualInformationMetric)
    assert metric.name == "gmi"


def test_registration_metric_symmetry_contract():
    deepmi = DeepMIMetric(_deepmi_sliding_window_cfg(), CountingEmbeddingModel())
    paired_deepmi = DeepMIMetric(_deepmi_sliding_window_cfg(), PairedChannelModel())
    mlp_deepmi = DeepMIMetric(_deepmi_sliding_window_cfg(), MLPHeadModel())

    assert deepmi.is_symmetric
    assert not paired_deepmi.is_symmetric
    assert not mlp_deepmi.is_symmetric
    assert SSDMetric.is_symmetric
    assert GlobalMutualInformationMetric.is_symmetric
    assert not LocorMetric.is_symmetric


def test_locor_direction_selection_respects_symmetry_override():
    registration_inputs = ["forward_inputs", "inverse_inputs"]
    initial_deformations = ["forward_deformation", "inverse_deformation"]

    symmetric_items = _active_direction_items(
        metric=SSDMetric(_ssd_cfg()),
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=False,
    )
    forced_bidirectional_items = _active_direction_items(
        metric=SSDMetric(_ssd_cfg()),
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=True,
    )
    asymmetric_items = _active_direction_items(
        metric=RecordingMetric(),
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=False,
    )

    assert [direction_index for direction_index, _ in symmetric_items] == [0]
    assert [direction_index for direction_index, _ in forced_bidirectional_items] == [0, 1]
    assert [direction_index for direction_index, _ in asymmetric_items] == [0, 1]


def test_gmi_loss_prefers_identical_images():
    metric = GlobalMutualInformationMetric(_gmi_cfg())
    fixed = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    identical_loss = metric.loss(fixed=fixed, warped_moving=fixed)
    shifted_loss = metric.loss(fixed=fixed, warped_moving=torch.roll(fixed, shifts=1, dims=2))
    assert identical_loss < shifted_loss


def test_gmi_loss_backpropagates_to_warped_image():
    metric = GlobalMutualInformationMetric(_gmi_cfg())
    fixed = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    warped = torch.roll(fixed, shifts=1, dims=2).clone().requires_grad_(True)
    loss = metric.loss(fixed=fixed, warped_moving=warped)
    loss.backward()
    assert warped.grad is not None
    assert torch.isfinite(warped.grad).all()


def test_gmi_masked_loss_uses_valid_voxels_only():
    metric = GlobalMutualInformationMetric(_gmi_cfg())
    fixed = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    warped = torch.roll(fixed, shifts=1, dims=2)
    valid_mask = torch.zeros_like(fixed, dtype=torch.bool)
    valid_mask[:, :, :2] = True
    masked_loss = metric._masked_loss(
        fixed=fixed,
        warped_moving=warped,
        valid_mask=valid_mask,
    )
    expected_loss = metric.loss(
        fixed=fixed[valid_mask].reshape(1, 1, -1),
        warped_moving=warped[valid_mask].reshape(1, 1, -1),
    )
    assert torch.allclose(masked_loss, expected_loss)


def test_gmi_clamps_small_unit_range_overshoot():
    image = torch.tensor([[[[[-1e-6, 0.5, 1.000001]]]]], dtype=torch.float32)
    clamped = _clamp_unit_range(image)
    assert float(clamped.min()) == 0.0
    assert float(clamped.max()) == 1.0


def test_gmi_rejects_large_images_outside_unit_range():
    image = torch.tensor([[[[[-0.1, 0.5, 1.1]]]]], dtype=torch.float32)
    try:
        _clamp_unit_range(image)
    except AssertionError:
        return
    raise AssertionError("GMI should reject inputs outside [0, 1]")


def test_registration_metric_uses_full_stage_grid_not_locor_similarity_grid():
    metric = RecordingMetric()
    values = torch.ones((1, 1, 5, 6, 7), dtype=torch.float32)
    mapping = SampledMapping(values=values, mask=torch.ones_like(values, dtype=torch.bool))

    metric.sampled_masked_loss(
        direction_index=0,
        reference_initialized=mapping,
        registered_moving=mapping,
        reference_image_parameters=None,
        similarity_coordinates=object(),
    )

    assert metric.input_shape == (1, 1, 5, 6, 7)


def test_ssd_multichannel_mode_averages_channels():
    metric = SSDMetric(_ssd_cfg(channel_mode="all"))
    fixed = torch.zeros((1, 2, 2, 2, 2), dtype=torch.float32)
    warped = torch.stack(
        [torch.ones_like(fixed[:, 0]), 3.0 * torch.ones_like(fixed[:, 0])],
        dim=1,
    )
    mask = torch.ones((1, 1, 2, 2, 2), dtype=torch.bool)

    loss = metric.sampled_masked_loss(
        direction_index=0,
        reference_initialized=SampledMapping(fixed, mask),
        registered_moving=SampledMapping(warped, mask),
        reference_image_parameters=None,
        similarity_coordinates=None,
    )

    assert torch.allclose(loss, torch.tensor(5.0))


def test_gmi_multichannel_mode_averages_channels():
    metric = GlobalMutualInformationMetric(_gmi_cfg(channel_mode="all"))
    first_channel = torch.linspace(0.0, 1.0, 27).reshape(1, 1, 3, 3, 3)
    second_channel = torch.linspace(0.0, 2.0, 27).reshape(1, 1, 3, 3, 3)
    fixed = torch.cat([first_channel, second_channel], dim=1)
    warped = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)
    mask = torch.ones((1, 1, 3, 3, 3), dtype=torch.bool)

    loss = metric.sampled_masked_loss(
        direction_index=0,
        reference_initialized=SampledMapping(fixed, mask),
        registered_moving=SampledMapping(warped, mask),
        reference_image_parameters=None,
        similarity_coordinates=None,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(warped.grad).all()


def test_deepmi_sliding_window_encodes_overlapping_pairs_and_keeps_moving_grad():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)

    metric.init_fixed(fixed)
    loss = metric.loss_and_backward(fixed=fixed, warped_moving=moving)

    assert len(metric._patch_grid_slices((3, 3, 3), (2, 2, 2))) == 8
    assert model.encode_batch_sizes == [4, 4, 4, 4]
    assert moving.grad is not None
    assert torch.isfinite(moving.grad).all()


def test_deepmi_sliding_window_reuses_fixed_embeddings_for_repeated_loss_calls():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,))

    metric.init_fixed(fixed)
    metric.loss(fixed=fixed, warped_moving=moving)
    metric.loss(fixed=fixed, warped_moving=moving)

    assert model.encode_batch_sizes == [4, 4, 4, 4, 4, 4]


def test_deepmi_p_joint_uses_calibrated_discriminator_probability():
    model = CalibratedSiglipModel()
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(embedding_score="p_joint"),
        model=model,
    )
    fixed_emb = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    moving_emb = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

    loss = metric._embedding_loss(fixed_emb=fixed_emb, moving_emb=moving_emb)
    expected = -torch.sigmoid(torch.tensor([[-1.25], [4.0 / 2**0.5 - 1.25]])).mean()

    torch.testing.assert_close(loss, expected)
    assert model.discriminate_calls == 1


def test_deepmi_sliding_window_backpropagates_before_encoding_next_chunk():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)
    metric.init_fixed(fixed)

    grad_ready_before_encode = []
    original_encode = model.encode

    def encode_and_record(imgs):
        grad_ready_before_encode.append(moving.grad is not None)
        return original_encode(imgs)

    model.encode = encode_and_record
    metric.loss_and_backward(fixed=fixed, warped_moving=moving)

    assert grad_ready_before_encode == [False, True]


def test_deepmi_streamed_backward_matches_full_loss_backward():
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,))
    full_scale = torch.tensor(0.9, requires_grad=True)
    streamed_scale = torch.tensor(0.9, requires_grad=True)
    full_moving = moving * full_scale
    streamed_moving = moving * streamed_scale
    full_metric = DeepMIMetric(_deepmi_sliding_window_cfg(), CountingEmbeddingModel())
    streamed_metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(),
        CountingEmbeddingModel(),
    )
    full_metric.init_fixed(fixed)
    streamed_metric.init_fixed(fixed)

    full_loss = full_metric.loss(fixed=fixed, warped_moving=full_moving)
    full_loss.backward()
    streamed_loss = streamed_metric.loss_and_backward(
        fixed=fixed,
        warped_moving=streamed_moving,
    )

    assert torch.allclose(streamed_loss, full_loss.detach())
    assert torch.allclose(streamed_scale.grad, full_scale.grad)


def test_deepmi_reuses_explicit_fixed_mapping_cache():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    mask = torch.ones_like(fixed, dtype=torch.bool)
    fixed_mapping = SampledMapping(values=fixed, mask=mask)
    metric.init_fixed_from_mapping(
        direction_index=1,
        reference_initialized=fixed_mapping,
    )

    for _ in range(2):
        moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)
        moving_mapping = SampledMapping(values=moving, mask=mask)
        metric.sampled_masked_loss_and_backward(
            direction_index=1,
            reference_initialized=fixed_mapping,
            registered_moving=moving_mapping,
            reference_image_parameters=None,
            similarity_coordinates=None,
            weight=1.0,
            retain_graph=False,
        )

    assert model.encode_batch_sizes == [4, 4, 4, 4, 4, 4]


def test_deepmi_multichannel_mode_scores_channels_as_single_channel_images():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(channel_mode="all"),
        model=model,
    )
    first_channel = torch.linspace(0.0, 1.0, 27).reshape(1, 1, 3, 3, 3)
    second_channel = torch.linspace(0.2, 0.8, 27).reshape(1, 1, 3, 3, 3)
    fixed = torch.cat([first_channel, second_channel], dim=1)
    moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)
    mask = torch.ones((1, 1, 3, 3, 3), dtype=torch.bool)
    fixed_mapping = SampledMapping(values=fixed, mask=mask)
    moving_mapping = SampledMapping(values=moving, mask=mask)

    metric.init_fixed_from_mapping(
        direction_index=0,
        reference_initialized=fixed_mapping,
    )
    metric.sampled_masked_loss_and_backward(
        direction_index=0,
        reference_initialized=fixed_mapping,
        registered_moving=moving_mapping,
        reference_image_parameters=None,
        similarity_coordinates=None,
        weight=1.0,
        retain_graph=False,
    )

    assert model.encode_batch_sizes == [4] * 8
    assert moving.grad[:, 0].abs().sum() > 0
    assert moving.grad[:, 1].abs().sum() > 0
