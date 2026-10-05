import pytest
import torch
from omegaconf import OmegaConf

from discriminator.fully_convolutional import FullyConvolutional3DSigLIP
from eval.metrics.sigmi import SigMIMetric
from eval.metrics.infonce import InfoNCEMetric
from eval.metrics.ssd import SSDMetric
from eval.registration.solvers.fireants_syn import MappingSyNLoss
from eval.registration.mapping_utils import (
    axis_aligned_nifti_affine,
    tensor_to_mapping,
)


@pytest.mark.parametrize("objective", ["siglip", "infonce"])
@pytest.mark.parametrize("blocks_per_stage", [1, 2])
@pytest.mark.parametrize("stride", [1, 3])
@pytest.mark.parametrize("inference_dtype", ["float32", "bfloat16"])
def test_sequential_backward_preserves_both_image_gradients(
    objective, blocks_per_stage, stride, inference_dtype, monkeypatch,
):
    torch.manual_seed(42)
    model = FullyConvolutional3DSigLIP(
        embedding_dim=8,
        n_negatives_per_positive=31,
        siglip_temp_init=10.0,
        siglip_temp_learnable=True,
        siglip_bias_init=-3.4339872044851463,
        siglip_bias_learnable=True,
        blocks_per_stage=blocks_per_stage,
        loss=objective,
    )
    size = model.receptive_field + 8
    first = torch.rand(1, 1, size, size + 2, size + 4)
    second = torch.rand_like(first)
    mask = torch.ones_like(first, dtype=torch.bool)
    mask[..., :size // 2, :size // 2, :size // 2] = False
    affine = axis_aligned_nifti_affine(torch.ones(3))
    results = []
    calls = []
    encode = model.encode

    def counted_encode(*args, **kwargs):
        calls.append(torch.is_grad_enabled())
        return encode(*args, **kwargs)

    monkeypatch.setattr(model, "encode", counted_encode)
    for enabled in (False, True):
        calls.clear()
        metric_class = InfoNCEMetric if objective == "infonce" else SigMIMetric
        metric = metric_class(
            OmegaConf.create({
                "stride": stride,
                "cost_volume": "negative_dot_product" if objective == "infonce" else "negative_pmi",
                "inference_dtype": inference_dtype,
                "memory_efficient_stride": stride,
            }),
            model,
        )
        assert metric.memory_efficient_backward is False
        metric.memory_efficient_backward = enabled
        inputs = [first.clone().requires_grad_(), second.clone().requires_grad_()]
        loss = metric.loss(
            tensor_to_mapping(inputs[0].sin(), mask, affine),
            tensor_to_mapping(inputs[1].sin(), mask, affine),
        )
        loss = 2.3 * loss + 0.1 * sum(value.square().mean() for value in inputs)
        gradients = torch.autograd.grad(loss, inputs)
        assert calls == ([False, True, True] if enabled else [True, True])
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert all(gradient.abs().sum() > 0 for gradient in gradients)
        results.append((loss.detach(), gradients))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for original, sequential in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(original, sequential, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_memory_efficient_flag_is_noop_for_ssd():
    torch.manual_seed(7)
    values = [torch.rand(1, 1, 9, 11, 13), torch.rand(1, 1, 9, 11, 13)]
    mask = torch.ones_like(values[0], dtype=torch.bool)
    affine = axis_aligned_nifti_affine(torch.ones(3))
    results = []
    for enabled in (False, True):
        metric = SSDMetric(OmegaConf.create({
            "channel_mode": "first",
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
        }))
        assert metric.memory_efficient_backward is False
        metric.memory_efficient_backward = enabled
        inputs = [value.clone().requires_grad_() for value in values]
        loss = metric.loss(
            tensor_to_mapping(inputs[0], mask, affine),
            tensor_to_mapping(inputs[1], mask, affine),
        )
        results.append((loss.detach(), torch.autograd.grad(loss, inputs)))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for direct, efficient in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(direct, efficient, rtol=0, atol=0)


@pytest.mark.parametrize("enabled", [False, True])
def test_syn_wrapper_selects_memory_efficient_backward(enabled):
    metric = SSDMetric(OmegaConf.create({
        "channel_mode": "first",
        "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
    }))
    assert metric.memory_efficient_backward is False
    wrapper = MappingSyNLoss(
        metric,
        axis_aligned_nifti_affine(torch.ones(3)),
        (9, 11, 13),
        OmegaConf.create({
            "mask_threshold": 0.999,
            "symmetrize_asymmetric_metrics": False,
            "memory_efficient_backward": enabled,
        }),
    )
    assert wrapper.metric is metric
    assert metric.memory_efficient_backward is enabled
