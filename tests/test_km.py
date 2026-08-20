import pytest
import torch

from eval.km import (
    aggregate_pair_metrics,
    direction_metrics_from_ranks,
    extract_patch_grid,
)


def test_extract_patch_grid_uses_monai_edge_slices():
    image = torch.ones((1, 70, 32, 31))
    patches, patch_slices = extract_patch_grid(
        image=image,
        patch_size=(32, 32, 32),
        include_edge_patches=True,
    )

    assert patches.shape == torch.Size([3, 1, 32, 32, 32])
    assert patch_slices == [
        (slice(0, 32), slice(0, 32), slice(0, 31)),
        (slice(32, 64), slice(0, 32), slice(0, 31)),
        (slice(38, 70), slice(0, 32), slice(0, 31)),
    ]


def test_extract_patch_grid_pads_small_axis():
    image = torch.ones((1, 4, 3, 2))
    patches, patch_slices = extract_patch_grid(
        image=image,
        patch_size=(4, 4, 4),
        include_edge_patches=True,
    )

    assert patches.shape == torch.Size([1, 1, 4, 4, 4])
    assert patch_slices == [(slice(0, 4), slice(0, 3), slice(0, 2))]
    assert patches[0, :, :, :3, :2].sum().item() == pytest.approx(image.sum().item())
    assert patches[0, :, :, 3, :].sum().item() == 0.0
    assert patches[0, :, :, :, 2:].sum().item() == 0.0


def test_direction_metrics_use_min_keypoint_denominator():
    metrics = direction_metrics_from_ranks(
        ranks=[1, 3],
        top_ks=[1, 3],
        n_keypoints_c1=2,
        n_keypoints_c2=4,
    )

    assert metrics["num_queries"] == 2
    assert metrics["mean_rank"] == pytest.approx(2.0)
    assert metrics["matching_score"] == pytest.approx(0.5)
    assert metrics["recall@1"] == pytest.approx(0.5)
    assert metrics["recall@3"] == pytest.approx(1.0)


def test_aggregate_pair_metrics_weights_recall_and_means_matching_score():
    pair_rows = [
        {
            "c1_to_c2_num_queries": 2,
            "c1_to_c2_mean_rank": 1.5,
            "c1_to_c2_matching_score": 0.5,
            "c1_to_c2_recall@1": 0.5,
            "c2_to_c1_num_queries": 2,
            "c2_to_c1_mean_rank": 1.0,
            "c2_to_c1_matching_score": 1.0,
            "c2_to_c1_recall@1": 1.0,
        },
        {
            "c1_to_c2_num_queries": 4,
            "c1_to_c2_mean_rank": 2.0,
            "c1_to_c2_matching_score": 0.25,
            "c1_to_c2_recall@1": 0.25,
            "c2_to_c1_num_queries": 4,
            "c2_to_c1_mean_rank": 3.0,
            "c2_to_c1_matching_score": 0.0,
            "c2_to_c1_recall@1": 0.0,
        },
    ]

    results = aggregate_pair_metrics(pair_rows=pair_rows, top_ks=[1])

    assert results["num_pairs"] == 2
    assert results["c1_to_c2"]["recall@1"] == pytest.approx(2 / 6)
    assert results["c1_to_c2"]["matching_score"] == pytest.approx(0.375)
    assert results["c2_to_c1"]["recall@1"] == pytest.approx(2 / 6)
    assert results["avg"]["matching_score"] == pytest.approx(0.4375)
