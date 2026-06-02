import pytest
import torch
from omegaconf import OmegaConf

from train.trainer import (
    DiscriminatorTrainer,
    _bce_with_logits_loss,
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


class FakeMLPHeadDiscriminator(torch.nn.Module):
    architecture = "mlp_head"

    def __init__(self, decoder_enabled):
        super().__init__()
        self.decoder_enabled = decoder_enabled

    def encode_multiple(self, multiple_imgs):
        return tuple(
            imgs.mean(dim=(2, 3, 4)).repeat(1, 3) for imgs in multiple_imgs
        )

    def discriminate_logits(self, a, b):
        return (a[:, :1] - b[:, :1]) + 0.5

    def logits_to_probabilities(self, logits):
        return torch.sigmoid(logits)

    def discriminate(self, a, b):
        return self.logits_to_probabilities(self.discriminate_logits(a, b))

    def reconstruct(self, emb):
        return emb[:, :1, None, None, None].expand(-1, 1, 16, 16, 16)


class FakeCLIPDiscriminator(FakeMLPHeadDiscriminator):
    architecture = "clip"

    def discriminate_logits(self, a, b):
        return a[:, :1] - b[:, :1]

    def logits_to_probabilities(self, logits):
        return ((logits + 1.0) * 0.5).clamp(0.0, 1.0)

    def discriminate(self, a, b):
        return self.logits_to_probabilities(self.discriminate_logits(a, b))


class FakeSiglipDiscriminator(FakeMLPHeadDiscriminator):
    architecture = "siglip"

    def discriminate_logits(self, a, b):
        return a[:, :1] - b[:, :1]

    def discriminate(self, a, b):
        return self.logits_to_probabilities(self.discriminate_logits(a, b))


def _trainer_cfg(
    reconstruction_weight,
    reconstruction_loss_type="l2",
    reconstruction_target="raw_input",
    infonce_weight=0.0,
    infonce_temperature=0.1,
    discriminator_ce_weight=1.0,
    discriminator_ce_normalization="pair_count",
):
    return OmegaConf.create(
        {
            "data": {
                "processing": {
                    "grouping": {
                        "group_size": 2,
                    },
                    "neg_construction": {
                        "mode": "random",
                        "random": {
                            "n_negatives_per_positive": 1,
                        },
                    },
                },
            },
            "train": {
                "effective_train_batch_size": 2,
                "micro_batch_size": 2,
                "train_loader_kwargs": {
                    "batch_size": 2,
                },
                "trainer_kwargs": {
                    "accumulate_grad_batches": 1,
                },
                "optimizer": {
                    "type": "adam",
                    "kwargs": {
                        "lr": 1e-4,
                    },
                },
                "loss": {
                    "discriminator_ce": {
                        "weight": discriminator_ce_weight,
                        "normalization": discriminator_ce_normalization,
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
                "batch_viz": {
                    "max_samples": 2,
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
def test_mlp_head_prediction_reconstructs_only_when_enabled(
    spacing,
    decoder_enabled,
):
    discriminator = FakeMLPHeadDiscriminator(decoder_enabled=decoder_enabled)
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(float(decoder_enabled)),
        discriminator=discriminator,
    )
    c1 = torch.randn(2, 1, 16, 16, 16) * float(spacing[0])
    c2 = torch.randn(2, 1, 16, 16, 16) * float(spacing[1])
    neg_indices = torch.tensor([[1], [0]])

    (
        pred_p_paired,
        labels,
        indices_1,
        indices_2,
        reconstruction,
        emb_c1,
        emb_c2,
        logits,
    ) = (
        trainer._predict_pair_batch(c1, c2, neg_indices)
    )

    assert pred_p_paired.shape == (4, 1)
    assert labels.shape == (4, 1)
    assert emb_c1.shape == (2, 3)
    assert emb_c2.shape == (2, 3)
    assert logits.shape == (4, 1)
    torch.testing.assert_close(pred_p_paired, torch.sigmoid(logits))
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


def test_bce_with_logits_loss_supports_batch_size_normalization():
    logits = torch.tensor([[1.0], [-1.0], [0.0], [2.0], [-2.0], [0.5]])
    labels = torch.tensor([[1.0], [0.0], [1.0], [0.0], [0.0], [1.0]])

    loss, per_pair_loss = _bce_with_logits_loss(
        logits,
        labels,
        batch_size=2,
        normalization="batch_size",
    )

    expected_per_pair = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
    )
    torch.testing.assert_close(per_pair_loss, expected_per_pair)
    torch.testing.assert_close(loss, expected_per_pair.sum() / 2)


def test_bce_with_logits_loss_supports_pair_count_normalization():
    logits = torch.tensor([[1.0], [-1.0], [0.0], [2.0]])
    labels = torch.tensor([[1.0], [0.0], [1.0], [0.0]])

    loss, per_pair_loss = _bce_with_logits_loss(
        logits,
        labels,
        batch_size=2,
        normalization="pair_count",
    )

    expected_per_pair = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
    )
    torch.testing.assert_close(per_pair_loss, expected_per_pair)
    torch.testing.assert_close(loss, expected_per_pair.mean())


def test_discriminator_loss_normalization_comes_from_config():
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(
            reconstruction_weight=0.0,
            discriminator_ce_normalization="batch_size",
        ),
        discriminator=FakeMLPHeadDiscriminator(decoder_enabled=False),
    )
    logits = torch.tensor([[1.0], [-1.0], [0.0], [2.0]])
    labels = torch.tensor([[1.0], [0.0], [1.0], [0.0]])

    loss, per_pair_loss = _bce_with_logits_loss(
        logits,
        labels,
        batch_size=2,
        normalization=trainer.cfg.train.loss.discriminator_ce.normalization,
    )

    expected_per_pair = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
    )
    torch.testing.assert_close(per_pair_loss, expected_per_pair)
    torch.testing.assert_close(loss, expected_per_pair.sum() / 2)


def test_compute_loss_allows_absent_discriminator_loss():
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(
            reconstruction_weight=0.0,
            discriminator_ce_weight=0.0,
            infonce_weight=1.5,
        ),
        discriminator=FakeMLPHeadDiscriminator(decoder_enabled=False),
    )
    emb_c1 = torch.eye(2)
    emb_c2 = torch.eye(2)

    losses = trainer._compute_loss(
        logits=torch.empty(0, 1),
        labels=torch.empty(0, 1),
        batch_size=2,
        c1=torch.empty(2, 1, 1, 1, 1),
        c2=torch.empty(2, 1, 1, 1, 1),
        reconstruction=None,
        emb_c1=emb_c1,
        emb_c2=emb_c2,
        group_idx=torch.tensor([0, 0]),
    )

    assert losses["discriminator_loss"] is None
    assert losses["reconstruction_loss"] is None
    assert losses["infonce_loss"] is not None
    torch.testing.assert_close(
        losses["loss"],
        1.5 * losses["infonce_loss"],
    )


def test_siglip_prediction_uses_logits_with_existing_negative_indices():
    discriminator = FakeSiglipDiscriminator(decoder_enabled=False)
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(reconstruction_weight=0.0),
        discriminator=discriminator,
    )
    c1 = torch.tensor([1.0, 2.0, 3.0]).view(3, 1, 1, 1, 1)
    c2 = torch.tensor([10.0, 20.0, 30.0]).view(3, 1, 1, 1, 1)
    neg_indices = torch.tensor([[1, 2], [0, 2], [0, 1]])

    (
        pred_p_paired,
        labels,
        indices_1,
        indices_2,
        _,
        _,
        _,
        logits,
    ) = trainer._predict_pair_batch(c1, c2, neg_indices)

    assert labels.shape == (9, 1)
    assert indices_1.tolist() == [0, 1, 2, 0, 0, 1, 1, 2, 2]
    assert indices_2.tolist() == [0, 1, 2, 1, 2, 0, 2, 0, 1]
    torch.testing.assert_close(pred_p_paired, torch.sigmoid(logits))


def test_clip_prediction_uses_range_mapped_cosine_probabilities():
    discriminator = FakeCLIPDiscriminator(decoder_enabled=False)
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(
            reconstruction_weight=0.0,
            discriminator_ce_weight=0.0,
            infonce_weight=1.0,
        ),
        discriminator=discriminator,
    )
    c1 = torch.tensor([1.0, 0.0]).view(2, 1, 1, 1, 1)
    c2 = torch.tensor([1.0, 2.0]).view(2, 1, 1, 1, 1)
    neg_indices = torch.tensor([[1], [0]])

    (
        pred_p_paired,
        _,
        _,
        _,
        _,
        _,
        _,
        logits,
    ) = trainer._predict_pair_batch(c1, c2, neg_indices)

    expected_pred = ((logits + 1.0) * 0.5).clamp(0.0, 1.0)
    torch.testing.assert_close(pred_p_paired, expected_pred)
    assert not torch.equal(pred_p_paired, torch.sigmoid(logits))


def test_sobel_gradient_magnitude_uses_normalized_kernels():
    x = torch.zeros(1, 1, 16, 16, 16)
    x[:, :, 8:] = 1.0

    magnitude = sobel_gradient_magnitude(x)

    assert float(magnitude.max()) <= 1.0


def test_reconstruction_target_can_use_raw_input():
    discriminator = FakeMLPHeadDiscriminator(decoder_enabled=True)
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
    discriminator = FakeMLPHeadDiscriminator(decoder_enabled=True)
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
    discriminator = FakeMLPHeadDiscriminator(decoder_enabled=True)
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
    discriminator = FakeMLPHeadDiscriminator(decoder_enabled=True)

    with pytest.raises(AssertionError, match="reconstruction target"):
        DiscriminatorTrainer(
            cfg=_trainer_cfg(
                reconstruction_weight=1.0,
                reconstruction_target="unknown",
            ),
            discriminator=discriminator,
        )


def test_clip_discriminator_requires_pure_infonce_training():
    discriminator = FakeCLIPDiscriminator(decoder_enabled=False)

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
