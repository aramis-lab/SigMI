import pytest
import torch
from omegaconf import OmegaConf

from train.trainer import (
    DiscriminatorTrainer,
    _build_pairs,
    _symmetric_group_infonce_loss,
    sobel_gradient_magnitude,
)


TRAINING_SPACINGS = [
    [0.75, 0.75, 0.75],
    [1.0, 1.0, 1.0],
    [1.5, 1.5, 1.5],
    [2.0, 2.0, 2.0],
    [3.0, 3.0, 3.0],
    [5.0, 5.0, 5.0],
    [8.0, 8.0, 8.0],
]


class FakeSharedEmbeddingDiscriminator(torch.nn.Module):
    architecture = "shared_embedding"

    def __init__(self, decoder_enabled):
        super().__init__()
        self.decoder_enabled = decoder_enabled

    def encode_multiple(self, multiple_imgs):
        return tuple(
            imgs.mean(dim=(2, 3, 4)).repeat(1, 3) for imgs in multiple_imgs
        )

    def discriminate(self, a, b):
        return torch.sigmoid((a[:, :1] - b[:, :1]) + 0.5)

    def reconstruct(self, emb):
        return emb[:, :1, None, None, None].expand(-1, 1, 16, 16, 16)


class FakeCosineSimilarityDiscriminator(FakeSharedEmbeddingDiscriminator):
    architecture = "cosine_similarity"


def _trainer_cfg(
    reconstruction_weight,
    reconstruction_loss_type="l2",
    reconstruction_target="raw_input",
    infonce_weight=0.0,
    infonce_temperature=0.1,
    discriminator_ce_weight=1.0,
):
    return OmegaConf.create(
        {
            "train": {
                "train_loader_kwargs": {
                    "batch_size": 2,
                },
                "loss": {
                    "discriminator_ce": {
                        "weight": discriminator_ce_weight,
                    },
                    "infonce": {
                        "weight": infonce_weight,
                        "temperature": infonce_temperature,
                    },
                    "reconstruction": {
                        "weight": reconstruction_weight,
                        "loss_type": reconstruction_loss_type,
                        "target": reconstruction_target,
                    },
                },
            }
        }
    )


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


@torch.no_grad()
@pytest.mark.parametrize("spacing", TRAINING_SPACINGS)
@pytest.mark.parametrize("decoder_enabled", [False, True])
def test_shared_embedding_prediction_reconstructs_only_when_enabled(
    spacing,
    decoder_enabled,
):
    discriminator = FakeSharedEmbeddingDiscriminator(decoder_enabled=decoder_enabled)
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(float(decoder_enabled)),
        discriminator=discriminator,
    )
    c1 = torch.randn(2, 1, 16, 16, 16) * float(spacing[0])
    c2 = torch.randn(2, 1, 16, 16, 16) * float(spacing[1])
    neg_indices = torch.tensor([[1], [0]])

    pred_p_paired, labels, indices_1, indices_2, reconstruction, emb_c1, emb_c2 = (
        trainer._predict_pair_batch(c1, c2, neg_indices)
    )

    assert pred_p_paired.shape == (4, 1)
    assert labels.shape == (4, 1)
    assert emb_c1.shape == (2, 3)
    assert emb_c2.shape == (2, 3)
    assert indices_1.tolist() == [0, 1, 0, 1]
    assert indices_2.tolist() == [0, 1, 1, 0]
    if decoder_enabled:
        assert reconstruction["c1"].shape == c1.shape
        assert reconstruction["c2"].shape == c2.shape
    else:
        assert reconstruction is None


def test_sobel_gradient_magnitude_preserves_input_shape():
    x = torch.zeros(2, 3, 16, 16, 16)
    x[:, :, 8:] = 1.0

    magnitude = sobel_gradient_magnitude(x)

    assert magnitude.shape == x.shape
    assert float(magnitude.max()) > 0.0


def test_symmetric_group_infonce_loss_is_low_for_matched_embeddings():
    emb_c1 = torch.eye(3)
    emb_c2 = torch.eye(3)
    group_idx = torch.tensor([0, 0, 0])

    loss = _symmetric_group_infonce_loss(
        emb_c1,
        emb_c2,
        group_idx,
        temperature=0.1,
    )

    assert loss.item() < 0.001


def test_symmetric_group_infonce_loss_handles_separate_groups():
    emb_c1 = torch.eye(4)
    emb_c2 = torch.eye(4)
    group_idx = torch.tensor([0, 0, 1, 1])

    loss = _symmetric_group_infonce_loss(
        emb_c1,
        emb_c2,
        group_idx,
        temperature=0.1,
    )

    assert loss.item() < 0.001


def test_sobel_gradient_magnitude_uses_normalized_kernels():
    x = torch.zeros(1, 1, 16, 16, 16)
    x[:, :, 8:] = 1.0

    magnitude = sobel_gradient_magnitude(x)

    assert float(magnitude.max()) <= 1.0


def test_reconstruction_target_can_use_raw_input():
    discriminator = FakeSharedEmbeddingDiscriminator(decoder_enabled=True)
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(
            reconstruction_weight=1.0,
            reconstruction_target="raw_input",
        ),
        discriminator=discriminator,
    )
    x = torch.randn(2, 1, 16, 16, 16)

    target = trainer._reconstruction_target(x)

    assert torch.equal(target, x)


def test_reconstruction_target_can_use_sobel_gradient_magnitude():
    discriminator = FakeSharedEmbeddingDiscriminator(decoder_enabled=True)
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(
            reconstruction_weight=1.0,
            reconstruction_target="sobel_gradient_magnitude",
        ),
        discriminator=discriminator,
    )
    x = torch.zeros(1, 1, 16, 16, 16)
    x[:, :, 8:] = 1.0

    target = trainer._reconstruction_target(x)

    assert torch.equal(target, sobel_gradient_magnitude(x))
    assert target.shape == x.shape


@pytest.mark.parametrize(
    ("loss_type", "expected"),
    [
        ("l1", 2.0),
        ("l2", 4.0),
    ],
)
def test_reconstruction_loss_type_controls_pointwise_loss(loss_type, expected):
    discriminator = FakeSharedEmbeddingDiscriminator(decoder_enabled=True)
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(
            reconstruction_weight=1.0,
            reconstruction_loss_type=loss_type,
        ),
        discriminator=discriminator,
    )
    prediction = torch.zeros(1, 1, 16, 16, 16)
    target = torch.full((1, 1, 16, 16, 16), 2.0)

    loss = trainer._single_reconstruction_loss(prediction, target)

    assert loss.item() == expected


def test_reconstruction_target_config_requires_known_mode():
    discriminator = FakeSharedEmbeddingDiscriminator(decoder_enabled=True)

    with pytest.raises(AssertionError, match="reconstruction target"):
        DiscriminatorTrainer(
            cfg=_trainer_cfg(
                reconstruction_weight=1.0,
                reconstruction_target="unknown",
            ),
            discriminator=discriminator,
        )


def test_cosine_similarity_discriminator_requires_pure_infonce_training():
    discriminator = FakeCosineSimilarityDiscriminator(decoder_enabled=False)

    DiscriminatorTrainer(
        cfg=_trainer_cfg(
            reconstruction_weight=0.0,
            discriminator_ce_weight=0.0,
            infonce_weight=1.0,
        ),
        discriminator=discriminator,
    )

    with pytest.raises(AssertionError, match="pure InfoNCE"):
        DiscriminatorTrainer(
            cfg=_trainer_cfg(
                reconstruction_weight=0.0,
                discriminator_ce_weight=1.0,
                infonce_weight=1.0,
            ),
            discriminator=discriminator,
        )
