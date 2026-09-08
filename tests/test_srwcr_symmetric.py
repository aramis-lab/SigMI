from composable_mapping import mappable
import pytest
import torch

from eval.metrics.srwcr_symmetric import (
    differentiable_local_least_squares_error,
    joint_regional_density,
)
from eval.metrics.srwcr_upstream.local_least_squares_error import (
    local_least_squares_error as upstream_loss,
)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('stride', [1, 2, 4])
@pytest.mark.parametrize('masked', [False, True])
def test_loss_and_moving_gradient_equal_locor_authors_srwcr(dtype, stride, masked):
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(23)
    moving = torch.rand(1, 1, 7, 9, 11, generator=generator, dtype=dtype, requires_grad=True)
    fixed = torch.rand(1, 1, 7, 9, 11, generator=generator, dtype=dtype, requires_grad=True)
    mask = torch.ones_like(moving, dtype=torch.bool)
    if masked:
        mask[..., :2, :, :] = False
        mask[..., :, 4:6, 3:7] = False
    actual = differentiable_local_least_squares_error(
        mappable(moving, mask=mask), mappable(fixed, mask=mask), stride, 8,
    )
    expected = upstream_loss(
        mappable(moving, mask=mask), mappable(fixed.detach(), mask=mask), stride, 8,
    )
    actual_moving, actual_fixed = torch.autograd.grad(actual.sum(), (moving, fixed))
    expected_moving = torch.autograd.grad(expected.sum(), moving)[0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_moving, expected_moving, atol=0, rtol=0)
    assert torch.isfinite(actual_fixed).all() and actual_fixed.abs().sum() > 0
    assert (actual_fixed[~mask] == 0).all()


@pytest.mark.parametrize('inputs_require_grad', [(True, True), (True, False), (False, True)])
def test_histogram_both_gradients_match_finite_differences(inputs_require_grad):
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(43)
    first = torch.rand(1, 2, 3, 4, 5, generator=generator, dtype=torch.float64,
                       requires_grad=inputs_require_grad[0])
    second = torch.rand(1, 3, 3, 4, 5, generator=generator, dtype=torch.float64,
                        requires_grad=inputs_require_grad[1])
    assert torch.autograd.gradcheck(
        joint_regional_density, (first, second, 2), fast_mode=True,
    )
