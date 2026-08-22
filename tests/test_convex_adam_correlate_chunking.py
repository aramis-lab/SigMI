import pytest
import torch

from eval.metrics.spatial_feature_ssd import _channel_chunked_correlate
from eval.registration.convex_adam_upstream.convex_adam_utils import (
    correlate as original_correlate,
)


CASES = (
    (1, 0, 1, (3, 4, 5), 1, torch.float32),
    (2, 1, 1, (4, 5, 6), 1, torch.float64),
    (11, 1, 2, (8, 10, 12), 4, torch.float32),
    (12, 2, 2, (8, 10, 12), 12, torch.float32),
    (13, 2, 2, (8, 10, 12), 12, torch.float32),
    (28, 3, 3, (9, 12, 15), 12, torch.float32),
    (128, 1, 2, (8, 10, 12), 12, torch.float32),
    (140, 2, 2, (8, 10, 12), 12, torch.float32),
)


@pytest.mark.parametrize(
    "channels,disp_hw,grid_sp,shape,channel_chunk_size,dtype",
    CASES,
)
def test_chunked_correlate_matches_original_across_shapes_and_channels(
    channels,
    disp_hw,
    grid_sp,
    shape,
    channel_chunk_size,
    dtype,
):
    generator = torch.Generator().manual_seed(
        channels + 10 * disp_hw + 100 * grid_sp
    )
    feature_shape = (
        1,
        channels,
        shape[0] // grid_sp,
        shape[1] // grid_sp,
        shape[2] // grid_sp,
    )
    fixed = torch.rand(feature_shape, generator=generator, dtype=dtype)
    moving = torch.rand(feature_shape, generator=generator, dtype=dtype)

    expected_costs, expected_argmin = original_correlate(
        fixed,
        moving,
        disp_hw,
        grid_sp,
        shape,
        channels,
    )
    actual_costs, actual_argmin = _channel_chunked_correlate(
        fixed,
        moving,
        disp_hw,
        grid_sp,
        shape,
        channels,
        channel_chunk_size=channel_chunk_size,
    )

    torch.testing.assert_close(actual_costs, expected_costs)
    assert torch.equal(actual_argmin, expected_argmin)


def test_correlate_is_exact_when_all_channels_fit_one_chunk():
    generator = torch.Generator().manual_seed(71)
    fixed = torch.rand((1, 13, 4, 5, 6), generator=generator)
    moving = torch.rand((1, 13, 4, 5, 6), generator=generator)

    expected = original_correlate(fixed, moving, 2, 2, (8, 10, 12), 13)
    actual = _channel_chunked_correlate(
        fixed,
        moving,
        2,
        2,
        (8, 10, 12),
        13,
        channel_chunk_size=13,
    )

    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


@pytest.mark.parametrize("channel_chunk_size", (1, 5, 12, 31))
def test_correlate_output_is_independent_of_channel_chunk_size(
    channel_chunk_size,
):
    generator = torch.Generator().manual_seed(83)
    fixed = torch.rand((1, 31, 4, 5, 6), generator=generator)
    moving = torch.rand((1, 31, 4, 5, 6), generator=generator)
    expected = original_correlate(fixed, moving, 2, 2, (8, 10, 12), 31)

    actual = _channel_chunked_correlate(
        fixed,
        moving,
        2,
        2,
        (8, 10, 12),
        31,
        channel_chunk_size=channel_chunk_size,
    )

    torch.testing.assert_close(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_correlate_preserves_exact_tie_breaking():
    fixed = torch.zeros((1, 140, 3, 4, 5))
    moving = torch.zeros_like(fixed)

    expected = original_correlate(fixed, moving, 3, 3, (9, 12, 15), 140)
    actual = _channel_chunked_correlate(
        fixed,
        moving,
        3,
        3,
        (9, 12, 15),
        140,
    )

    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert torch.equal(actual[1], torch.zeros_like(actual[1]))


def test_correlate_rejects_nonpositive_channel_chunk_size():
    features = torch.zeros((1, 1, 2, 2, 2))

    with pytest.raises(AssertionError):
        _channel_chunked_correlate(
            features,
            features,
            1,
            1,
            (2, 2, 2),
            1,
            channel_chunk_size=0,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_chunked_correlate_matches_original_on_cuda():
    generator = torch.Generator(device="cuda").manual_seed(97)
    fixed = torch.rand((1, 140, 4, 5, 6), generator=generator, device="cuda")
    moving = torch.rand((1, 140, 4, 5, 6), generator=generator, device="cuda")

    expected = original_correlate(fixed, moving, 2, 2, (8, 10, 12), 140)
    actual = _channel_chunked_correlate(
        fixed,
        moving,
        2,
        2,
        (8, 10, 12),
        140,
    )

    torch.testing.assert_close(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
