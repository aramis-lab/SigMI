import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from utils.checkpoint import load_discriminator_from_snapshot

from discriminator.fully_convolutional import (
    FullyConvolutional3DSigLIP,
    infer_negatives_per_positive,
    main,
    p_joint,
)


def _model(
    embedding_dim=8,
    n_negatives_per_positive=31,
    siglip_temp_init=10.0,
    siglip_temp_learnable=True,
    siglip_bias_init=-math.log(31.0),
    siglip_bias_learnable=True,
):
    return FullyConvolutional3DSigLIP(
        embedding_dim=embedding_dim,
        n_negatives_per_positive=n_negatives_per_positive,
        siglip_temp_init=siglip_temp_init,
        siglip_temp_learnable=siglip_temp_learnable,
        siglip_bias_init=siglip_bias_init,
        siglip_bias_learnable=siglip_bias_learnable,
    )


def _negative_sampling_cfg(micro_batch_size=8):
    return OmegaConf.create(
        {
            "train": {
                "micro_batch_size": micro_batch_size,
            }
        }
    )


def _make_all_convolution_paths_positive(model):
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Conv3d):
                fan_in = module.weight[0].numel()
                module.weight.fill_(1.0 / fan_in)
                if module.bias is not None:
                    module.bias.zero_()


def test_model_is_standalone_and_derives_resnet_stage_widths():
    model = _model(embedding_dim=256)

    assert type(model).__bases__ == (nn.Module,)
    assert model.stage_channels == (32, 64, 128, 256)


def test_sixteen_valid_spatial_convolutions_define_receptive_field_33():
    model = _model()
    spatial_convolutions = [
        module
        for module in model.modules()
        if isinstance(module, nn.Conv3d) and module.kernel_size == (3, 3, 3)
    ]

    assert len(spatial_convolutions) == 16
    assert all(module.stride == (1, 1, 1) for module in spatial_convolutions)
    assert all(module.padding == (0, 0, 0) for module in spatial_convolutions)
    assert all(module.dilation == (1, 1, 1) for module in spatial_convolutions)

    receptive_field = 1
    for convolution in spatial_convolutions:
        receptive_field += convolution.dilation[0] * (
            convolution.kernel_size[0] - 1
        )

    assert receptive_field == model.receptive_field == 33


def test_encode_reduces_each_arbitrary_spatial_dimension_by_32():
    torch.set_num_threads(1)
    model = _model().eval()
    volumes = torch.randn(2, 1, 34, 35, 36)

    with torch.no_grad():
        embeddings = model.encode(volumes)

    assert embeddings.shape == (2, 8, 2, 3, 4)


@pytest.mark.parametrize("stride", [2, 3, 4, 5, 8])
def test_arbitrary_stride_is_byte_identical_to_dense_subsampling(stride):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = _model().eval()
    volumes = torch.randn(2, 1, 49, 50, 51)

    with torch.no_grad():
        dense_embeddings = model.encode(volumes)
        strided_embeddings = model.encode(volumes, stride=stride)

    assert torch.equal(
        strided_embeddings,
        dense_embeddings[..., ::stride, ::stride, ::stride],
    )


def test_stride_four_has_exact_contiguous_33_cube_gradient_support():
    torch.set_num_threads(1)
    model = _model().double().eval()
    _make_all_convolution_paths_positive(model)
    volume = torch.ones(
        1,
        1,
        41,
        41,
        41,
        dtype=torch.float64,
        requires_grad=True,
    )

    model.encode(volume, stride=4)[0, 0, 1, 1, 1].backward()

    gradient_support = volume.grad[0, 0] != 0
    expected_support = torch.zeros_like(gradient_support)
    expected_support[4:37, 4:37, 4:37] = True
    assert torch.equal(gradient_support, expected_support)
    assert gradient_support.sum() == 33**3


def test_stride_four_patch_is_byte_identical_in_different_surroundings():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = _model().eval()
    patch = torch.randn(1, 1, 33, 33, 33)
    first_padded_patch = F.pad(
        patch,
        (4, 3, 8, 1, 12, 2),
        value=-2.0,
    )
    second_padded_patch = F.pad(
        patch,
        (12, 1, 4, 7, 8, 6),
        value=10_000.0,
    )

    with torch.no_grad():
        first_embeddings = model.encode(first_padded_patch, stride=4)
        second_embeddings = model.encode(second_padded_patch, stride=4)

    assert torch.equal(
        first_embeddings[0, :, 3, 2, 1],
        second_embeddings[0, :, 2, 1, 3],
    )


def test_encode_with_padding_returns_exactly_one_embedding_per_input_voxel():
    torch.set_num_threads(1)
    model = _model().eval()
    volumes = torch.randn(2, 1, 5, 6, 7)
    with torch.no_grad():
        embeddings = model.encode(volumes, pad=True)
        expected_embeddings = model.encode(
            F.pad(volumes, (16,) * 6, value=0.0)
        )

    assert embeddings.shape == (2, 8, 5, 6, 7)
    assert torch.equal(embeddings, expected_embeddings)


def test_encode_multiple_calls_encode_once_and_restores_batch_groups(monkeypatch):
    torch.set_num_threads(1)
    model = _model().eval()
    volume_batches = [
        torch.randn(2, 1, 34, 34, 34),
        torch.randn(1, 1, 34, 34, 34),
    ]
    encode_calls = 0
    original_encode = model.encode

    def counted_encode(volumes, stride=1, pad=False):
        nonlocal encode_calls
        encode_calls += 1
        return original_encode(volumes, stride=stride, pad=pad)

    monkeypatch.setattr(model, "encode", counted_encode)
    with torch.no_grad():
        multiple_embeddings = model.encode_multiple(volume_batches)
        expected_embeddings = original_encode(torch.cat(volume_batches, dim=0))

    assert encode_calls == 1
    assert isinstance(multiple_embeddings, tuple)
    assert [embeddings.shape for embeddings in multiple_embeddings] == [
        (2, 8, 2, 2, 2),
        (1, 8, 2, 2, 2),
    ]
    torch.testing.assert_close(
        torch.cat(multiple_embeddings, dim=0),
        expected_embeddings,
    )


def test_logit_uses_siglip_temp_dot_product_and_siglip_bias_at_any_shape():
    model = _model(embedding_dim=3)
    with torch.no_grad():
        model.siglip_log_temp.fill_(math.log(2.5))
        model.siglip_bias.fill_(-0.75)
    first_embeddings = torch.randn(2, 3, 4, 2, 1)
    second_embeddings = torch.randn(2, 3, 4, 2, 1)

    logits = model.logit(first_embeddings, second_embeddings)
    expected_dot_product = (
        F.normalize(first_embeddings, dim=1)
        * F.normalize(second_embeddings, dim=1)
    ).sum(dim=1, keepdim=True)

    assert logits.shape == (2, 1, 4, 2, 1)
    torch.testing.assert_close(logits, 2.5 * expected_dot_product - 0.75)


def test_logit_matrix_scores_all_embeddings_without_flat_pair_indices():
    model = _model(embedding_dim=3)
    with torch.no_grad():
        model.siglip_log_temp.fill_(math.log(2.5))
        model.siglip_bias.fill_(-0.75)
    first_embeddings = torch.randn(2, 3, 1, 1, 1)
    second_embeddings = torch.randn(3, 3, 1, 1, 1)

    logits = model.logit_matrix(first_embeddings, second_embeddings)
    expected = torch.stack(
        [
            torch.stack(
                [
                    model.logit(first[None], second[None]).squeeze(0)
                    for second in second_embeddings
                ]
            )
            for first in first_embeddings
        ]
    ).squeeze(2)

    assert logits.shape == (2, 3, 1, 1, 1)
    torch.testing.assert_close(logits, expected)


def test_pmi_removes_training_prior_log_odds():
    model = _model(n_negatives_per_positive=31)
    logits = torch.tensor([-4.0, 0.0, 2.0])

    pmi = model.pmi(logits)

    torch.testing.assert_close(model.pi_train, torch.tensor(1.0 / 32.0))
    assert "pi_train" in model.state_dict()
    torch.testing.assert_close(pmi, logits + math.log(31.0))


def test_siglip_temp_and_bias_initialization_and_learnability():
    model = _model(
        siglip_temp_init=7.5,
        siglip_temp_learnable=False,
        siglip_bias_init=-4.0,
        siglip_bias_learnable=True,
    )

    torch.testing.assert_close(model.siglip_temp, torch.tensor(7.5))
    torch.testing.assert_close(model.siglip_log_temp, torch.tensor(math.log(7.5)))
    torch.testing.assert_close(model.siglip_bias, torch.tensor(-4.0))
    assert model.siglip_log_temp.requires_grad is False
    assert model.siglip_bias.requires_grad is True


def test_initial_siglip_logit_and_pmi_with_default_calibration():
    model = _model(n_negatives_per_positive=31)
    embeddings = torch.randn(2, 8, 3, 2, 1)

    logits = model.logit(embeddings, embeddings)
    pmi = model.pmi(logits)

    torch.testing.assert_close(
        logits,
        torch.full_like(logits, 10.0 - math.log(31.0)),
    )
    torch.testing.assert_close(pmi, torch.full_like(pmi, 10.0))


def test_p_joint_adds_the_requested_test_prior_to_pmi():
    pmi = torch.tensor([-2.0, 0.0, 2.0])
    pi_test = 0.25
    expected_logits = pmi + math.log(0.25 / 0.75)

    torch.testing.assert_close(
        p_joint(pmi, pi_test),
        torch.sigmoid(expected_logits),
    )


def test_p_joint_recovers_training_posterior_from_pmi_and_training_prior():
    model = _model(n_negatives_per_positive=31)
    training_logits = torch.tensor([-4.0, 0.0, 2.0])

    probability = p_joint(
        model.pmi(training_logits),
        float(model.pi_train.item()),
    )

    torch.testing.assert_close(probability, torch.sigmoid(training_logits))


@pytest.mark.parametrize(
    ("micro_batch_size", "expected_negatives"),
    [(2, 1), (8, 7), (32, 31)],
)
def test_infer_negatives_per_positive(micro_batch_size, expected_negatives):
    assert (
        infer_negatives_per_positive(_negative_sampling_cfg(micro_batch_size))
        == expected_negatives
    )


def test_center_embedding_is_byte_identical_under_different_outer_padding():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = _model().train()
    patch = torch.randn(1, 1, 33, 33, 33)
    first_padded_patch = F.pad(patch, (4, 2, 3, 5, 2, 6), value=-2.0)
    second_padded_patch = F.pad(patch, (1, 5, 6, 2, 4, 4), value=3.0)

    with torch.no_grad():
        first_embeddings = model.encode(first_padded_patch)
        second_embeddings = model.encode(second_padded_patch)

    first_center_embedding = first_embeddings[0, :, 2, 3, 4]
    second_center_embedding = second_embeddings[0, :, 4, 6, 1]
    assert torch.equal(first_center_embedding, second_center_embedding)


def test_center_embedding_gradient_support_is_exact_contiguous_33_cube():
    torch.set_num_threads(1)
    model = _model().double().eval()
    _make_all_convolution_paths_positive(model)
    volume = torch.ones(
        1,
        1,
        35,
        35,
        35,
        dtype=torch.float64,
        requires_grad=True,
    )

    center_embedding = model.encode(volume)[0, 0, 1, 1, 1]
    center_embedding.backward()

    gradient_support = volume.grad[0, 0] != 0
    expected_support = torch.zeros_like(gradient_support)
    expected_support[1:34, 1:34, 1:34] = True
    assert torch.equal(gradient_support, expected_support)
    assert gradient_support.sum() == 33**3


def test_main_reports_equal_center_embeddings(capsys):
    torch.set_num_threads(1)

    main()

    stdout = capsys.readouterr().out
    assert "center embeddings are equal: True" in stdout
    assert (
        "stride-4 embeddings are equal to every fourth dense embedding: True"
        in stdout
    )
    assert (
        "stride-4 patch embeddings are equal in different surroundings: True"
        in stdout
    )


@pytest.mark.parametrize(
    'kernels,receptive_field,widths,parameter_count',
    [
        ([3, 1], 9, [16, 32, 64, 128], 383298),
        ([3, 1], 17, [16, 32, 64, 128], 949058),
        ([3, 3], 33, [16, 32, 64, 128], 2080578),
        ([5, 5], 65, [7, 15, 30, 60], 2095672),
    ],
)
def test_receptive_field_variants(kernels, receptive_field, widths, parameter_count):
    torch.set_num_threads(1)
    cfg = OmegaConf.load(
        Path(__file__).resolve().parents[1]
        / f"config/discriminator/fully_convolutional_rf{receptive_field}.yaml"
    )
    assert cfg.embedding_dim == 128
    assert cfg.blocks_per_stage == 2
    assert list(cfg.kernel_sizes) == kernels
    assert list(cfg.stage_channels) == widths
    model = FullyConvolutional3DSigLIP(
        embedding_dim=128,
        n_negatives_per_positive=31,
        siglip_temp_init=10.0,
        siglip_temp_learnable=True,
        siglip_bias_init=-math.log(31.0),
        siglip_bias_learnable=True,
        blocks_per_stage=2,
        kernel_sizes=kernels,
        pointwise_second_block=receptive_field == 9,
        stage_channels=widths,
    )
    assert sum(p.numel() for p in model.parameters()) == parameter_count
    assert model.receptive_field == receptive_field
    assert sum(len(stage) for stage in model.residual_stages) == 8
    assert all(
        [block.conv1.kernel_size[0], block.conv2.kernel_size[0]] == ([1, 1] if receptive_field == 9 and index == 1 else kernels)
        for stage in model.residual_stages for index, block in enumerate(stage)
    )

    # use narrow channels to check the same spatial graph cheaply on CPU.
    model = FullyConvolutional3DSigLIP(
        embedding_dim=2,
        n_negatives_per_positive=31,
        siglip_temp_init=10.0,
        siglip_temp_learnable=True,
        siglip_bias_init=-math.log(31.0),
        siglip_bias_learnable=True,
        blocks_per_stage=2,
        kernel_sizes=kernels,
        pointwise_second_block=receptive_field == 9,
        stage_channels=[1, 1, 1, 1],
    ).double().eval()
    _make_all_convolution_paths_positive(model)
    shape = (receptive_field + 2, receptive_field + 3, receptive_field + 4)
    volume = torch.ones(1, 1, *shape, dtype=torch.float64, requires_grad=True)
    dense = model.encode(volume)
    strided = model.encode(volume, stride=2)
    torch.testing.assert_close(strided, dense[..., ::2, ::2, ::2])
    crop = volume[..., 2:2 + receptive_field, 2:2 + receptive_field, 2:2 + receptive_field]
    torch.testing.assert_close(strided[..., 1:2, 1:2, 1:2], model.encode(crop))
    strided[0, 0, 1, 1, 1].backward()
    support = torch.zeros_like(volume, dtype=torch.bool)
    support[..., 2:2 + receptive_field, 2:2 + receptive_field, 2:2 + receptive_field] = True
    assert torch.equal(volume.grad != 0, support)


@pytest.mark.parametrize("loss", ["siglip", "infonce"])
def test_rf9_snapshot_reload_preserves_architecture_and_scores(tmp_path, loss):
    cfg = OmegaConf.create({
        "train": {"micro_batch_size": 32},
        "discriminator": {
            "embedding_dim": 8, "blocks_per_stage": 2,
            "stage_channels": [1, 2, 4, 8], "kernel_sizes": [3, 1],
            "pointwise_second_block": True,
            "siglip_temp": {"init": 10.0, "learnable": True},
            "siglip_bias": {"init": -math.log(31), "learnable": True},
            "loss": loss,
        },
    })
    model = FullyConvolutional3DSigLIP(
        8, 31, 10.0, True, -math.log(31), True,
        stage_channels=[1, 2, 4, 8], kernel_sizes=[3, 1], pointwise_second_block=True, loss=loss,
    )
    config_path = tmp_path / "config.yaml"
    checkpoint_path = tmp_path / "last-1.ckpt"
    OmegaConf.save(cfg, config_path)
    torch.save({"state_dict": {f"discriminator.{key}": value for key, value in model.state_dict().items()}}, checkpoint_path)
    restored = load_discriminator_from_snapshot(
        Path(__file__).resolve().parents[1], checkpoint_path, config_path,
    )
    assert restored.receptive_field == 9
    assert restored.loss == loss
    patch = torch.randn(2, 1, 9, 9, 9)
    embeddings = model.encode(patch)
    torch.testing.assert_close(restored.encode(patch), embeddings, rtol=0, atol=0)
    torch.testing.assert_close(
        restored.pmi(restored.logit(embeddings[:1], embeddings[1:])),
        model.pmi(model.logit(embeddings[:1], embeddings[1:])),
        rtol=0, atol=0,
    )



def test_infonce_scores_keep_only_learned_temperature():
    model = FullyConvolutional3DSigLIP(8, 2, 10.0, True, -100.0, True, loss="infonce")
    first = torch.randn(3, 8, 1, 1, 1)
    second = torch.randn_like(first)
    expected = 10.0 * (F.normalize(first, dim=1) * F.normalize(second, dim=1)).sum(dim=1, keepdim=True)
    logits = model.logit(first, second)
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(model.pmi(logits), expected)
    matrix = model.logit_matrix(first, second).reshape(3, 3)
    torch.testing.assert_close(matrix.diag(), logits.flatten())
    assert model.siglip_bias is None
    assert "siglip_bias" not in model.state_dict()
    assert "siglip_bias" not in dict(model.named_parameters())
