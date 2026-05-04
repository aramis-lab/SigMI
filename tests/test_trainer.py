import torch

from train.trainer import _build_pairs


def test_build_pairs_supports_multiple_negative_indices():
    emb_1 = torch.tensor([[10.0], [20.0], [30.0]])
    emb_2 = torch.tensor([[1.0], [2.0], [3.0]])
    neg_indices = torch.tensor([[1, 2], [0, 2], [0, 1]])

    pair_emb_1, pair_emb_2, labels, indices_1, indices_2 = _build_pairs(
        emb_1,
        emb_2,
        neg_indices,
    )

    assert pair_emb_1.tolist() == [
        [10.0],
        [20.0],
        [30.0],
        [10.0],
        [10.0],
        [20.0],
        [20.0],
        [30.0],
        [30.0],
    ]
    assert pair_emb_2.tolist() == [
        [1.0],
        [2.0],
        [3.0],
        [2.0],
        [3.0],
        [1.0],
        [3.0],
        [1.0],
        [2.0],
    ]
    assert labels.tolist() == [
        [1.0],
        [1.0],
        [1.0],
        [0.0],
        [0.0],
        [0.0],
        [0.0],
        [0.0],
        [0.0],
    ]
    assert indices_1.tolist() == [0, 1, 2, 0, 0, 1, 1, 2, 2]
    assert indices_2.tolist() == [0, 1, 2, 1, 2, 0, 2, 0, 1]
