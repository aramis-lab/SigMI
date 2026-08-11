from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from train.trainer import (
    DiscriminatorTrainer,
    _bce_with_logits_loss,
    _build_lr_scheduler,
    _build_optimizer,
    _build_pairs,
    _scale_variable_microbatch_loss,
    _symmetric_group_infonce_loss,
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

    def __init__(self):
        super().__init__()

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
    infonce_weight=0.0,
    infonce_temperature=0.1,
    discriminator_ce_weight=1.0,
    discriminator_ce_normalization="pair_count",
):
    return OmegaConf.create(
        {
            "seed": 42,
            "train": {
                "data_pipeline": {
                    "grouping": {
                        "group_size": 2,
                    },
                    "deformed_negative_pairs": {
                        "n_copies_per_positive": 0,
                    },
                    "neg_construction": {
                        "mode": "random",
                        "random": {
                            "n_negatives_per_positive": 1,
                        },
                    },
                },
                "effective_train_batch_size": 2,
                "micro_batch_size": 2,
                "train_loader_kwargs": {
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
                "lr_scheduler": {
                    "type": "none",
                    "interval": "step",
                    "frequency": 1,
                    "kwargs": {
                        "T_max": 10,
                        "eta_min": 1e-6,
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
                },
                "batch_viz": {
                    "max_samples": 2,
                    "train_batches": 0,
                    "val_batches": 0,
                },
            }
        }
    )


def test_batch_visualization_schedule_logs_only_the_first_configured_batches():
    cfg = _trainer_cfg()
    cfg.train.batch_viz.train_batches = 4
    cfg.train.batch_viz.val_batches = 2
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeMLPHeadDiscriminator(),
    )

    train_due = [
        iteration
        for _ in range(10)
        for due, iteration in [trainer._batch_viz_due("train")]
        if due
    ]
    val_due = [
        iteration
        for _ in range(5)
        for due, iteration in [trainer._batch_viz_due("val")]
        if due
    ]

    assert train_due == [1, 2, 3, 4]
    assert val_due == [1, 2]


def test_build_optimizer_supports_adamw_with_high_weight_decay():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer_cfg = OmegaConf.create(
        {
            "type": "adamw",
            "kwargs": {
                "lr": 1e-4,
                "weight_decay": 0.1,
            },
        }
    )

    optimizer = _build_optimizer(optimizer_cfg, [parameter])

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.1)


def test_build_lr_scheduler_supports_stepwise_cosine_annealing():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.Adam([parameter], lr=1e-4)
    scheduler_cfg = OmegaConf.create(
        {
            "type": "cosine_annealing",
            "interval": "step",
            "frequency": 1,
            "kwargs": {
                "T_max": 10,
                "eta_min": 1e-6,
            },
        }
    )

    scheduler = _build_lr_scheduler(scheduler_cfg, optimizer)
    for _ in range(10):
        optimizer.step()
        scheduler.step()

    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert scheduler.get_last_lr()[0] == pytest.approx(1e-6)


def test_build_pairs_supports_multiple_negative_indices():
    emb_1 = torch.tensor([[10.0], [20.0], [30.0]])
    emb_2 = torch.tensor([[1.0], [2.0], [3.0]])
    neg_indices = torch.tensor([[1, 2], [0, 2], [0, 1]])

    pair_emb_1, pair_emb_2, labels, indices_1, indices_2 = _build_pairs(
        emb_1,
        emb_2,
        neg_indices,
        torch.ones(3, dtype=torch.bool),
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


def test_build_pairs_labels_deformed_copies_as_direct_negatives():
    emb_1 = torch.tensor([[10.0], [20.0], [11.0], [21.0]])
    emb_2 = torch.tensor([[1.0], [2.0], [1.1], [2.1]])
    neg_indices = torch.tensor([[1], [0], [1], [0]])
    is_positive_pair = torch.tensor([True, True, False, False])

    _, _, labels, indices_1, indices_2 = _build_pairs(
        emb_1,
        emb_2,
        neg_indices,
        is_positive_pair,
    )

    assert labels.squeeze(1).tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert indices_1.tolist() == [0, 1, 2, 3, 0, 1]
    assert indices_2.tolist() == [0, 1, 2, 3, 1, 0]


@torch.no_grad()
@pytest.mark.parametrize("spacing", TRAINING_SPACINGS)
def test_mlp_head_prediction_returns_pairwise_outputs(spacing):
    discriminator = FakeMLPHeadDiscriminator()
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(),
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
        emb_c1,
        emb_c2,
        logits,
    ) = (
        trainer._predict_pair_batch(
            c1,
            c2,
            neg_indices,
            torch.ones(2, dtype=torch.bool),
        )
    )

    assert pred_p_paired.shape == (4, 1)
    assert labels.shape == (4, 1)
    assert emb_c1.shape == (2, 3)
    assert emb_c2.shape == (2, 3)
    assert logits.shape == (4, 1)
    torch.testing.assert_close(pred_p_paired, torch.sigmoid(logits))
    assert indices_1.tolist() == [0, 1, 0, 1]
    assert indices_2.tolist() == [0, 1, 1, 0]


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


def test_pair_count_normalization_is_invariant_to_explicit_negative_count():
    baseline_logits = torch.zeros((4, 1))
    baseline_labels = torch.tensor([[1.0], [1.0], [0.0], [0.0]])
    augmented_logits = torch.zeros((10, 1))
    augmented_labels = torch.tensor(
        [
            [1.0],
            [1.0],
            [0.0],
            [0.0],
            [0.0],
            [0.0],
            [0.0],
            [0.0],
            [0.0],
            [0.0],
        ]
    )

    baseline_loss, _ = _bce_with_logits_loss(
        baseline_logits,
        baseline_labels,
        batch_size=2,
        normalization="pair_count",
    )
    augmented_loss, _ = _bce_with_logits_loss(
        augmented_logits,
        augmented_labels,
        batch_size=2,
        normalization="pair_count",
    )

    torch.testing.assert_close(augmented_loss, baseline_loss)


def test_variable_microbatch_loss_scales_by_actual_sample_count():
    loss = torch.tensor(3.0)

    scaled = _scale_variable_microbatch_loss(
        loss=loss,
        batch_size=2,
        nominal_batch_size=32,
    )
    full = _scale_variable_microbatch_loss(
        loss=loss,
        batch_size=32,
        nominal_batch_size=32,
    )

    torch.testing.assert_close(scaled, torch.tensor(3.0 / 16.0))
    torch.testing.assert_close(full, loss)


def test_training_step_logs_raw_loss_and_returns_sample_weighted_loss():
    cfg = _trainer_cfg()
    cfg.train.effective_train_batch_size = 4
    cfg.train.micro_batch_size = 4
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeMLPHeadDiscriminator(),
    )
    logged = {}

    def capture_log(name, value, **kwargs):
        logged[name] = value

    trainer.log = capture_log
    batch = {
        "c1": torch.tensor([1.0, 2.0]).view(2, 1, 1, 1, 1),
        "c2": torch.tensor([1.5, 2.5]).view(2, 1, 1, 1, 1),
        "neg_indices": torch.tensor([[1], [0]]),
        "group_idx": torch.tensor([0, 0]),
        "is_positive_pair": torch.tensor([True, True]),
        "source_volume_count": torch.tensor([2, 2]),
    }

    optimization_loss = trainer.training_step(batch=batch, batch_idx=0)

    torch.testing.assert_close(optimization_loss, logged["train/loss"] * 0.5)
    torch.testing.assert_close(logged["train/optimization_loss"], optimization_loss)
    assert "train/bce_loss_per_pair" in logged
    assert logged["train/micro_batch_size"] == 2.0
    assert logged["train/source_volume_count"] == 2.0


def test_validation_progress_bar_shows_auroc_instead_of_bce_loss():
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(),
        discriminator=FakeMLPHeadDiscriminator(),
    )
    logged_kwargs = {}

    def capture_log(name, value, **kwargs):
        logged_kwargs[name] = kwargs

    trainer.log = capture_log
    trainer._trainer = type("Trainer", (), {"sanity_checking": False})()
    batch = {
        "c1": torch.tensor([1.0, 2.0]).view(2, 1, 1, 1, 1),
        "c2": torch.tensor([1.5, 2.5]).view(2, 1, 1, 1, 1),
        "neg_indices": torch.tensor([[1], [0]]),
        "group_idx": torch.tensor([0, 0]),
        "is_positive_pair": torch.tensor([True, True]),
        "spacing": torch.ones(2, 3),
    }

    trainer.validation_step(batch=batch, batch_idx=0)

    assert logged_kwargs["val/bce_loss"]["prog_bar"] is False
    assert logged_kwargs["val/auroc"]["prog_bar"] is True


def test_validation_hydra_log_shows_auroc_instead_of_bce_loss(caplog):
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(),
        discriminator=FakeMLPHeadDiscriminator(),
    )
    trainer._trainer = type(
        "Trainer",
        (),
        {
            "sanity_checking": False,
            "global_step": 2000,
            "callback_metrics": {
                "train/bce_loss": torch.tensor(0.1234),
                "val/bce_loss": torch.tensor(0.4321),
                "val/auroc": torch.tensor(0.9877),
                "val/registration_tre_mean_mm": torch.tensor(2.3456),
            },
        },
    )()

    with caplog.at_level("INFO", logger="train.trainer"):
        trainer.on_validation_end()

    assert (
        "val at step 002000 | train/bce_loss: 0.1234 | val/auroc: 0.9877 | "
        "val/registration_tre_mean_mm: 2.3456"
        in caplog.messages
    )
    assert all("val/bce_loss" not in message for message in caplog.messages)


def test_extensive_validation_runs_both_evaluations_on_one_cadence(
    tmp_path,
    monkeypatch,
):
    cfg = _trainer_cfg()
    cfg.train.extensive_validation = {
        "start_step": 1000,
        "every_n_train_steps": 1000,
        "checkpoint_dir": "checkpoints",
        "checkpoint_filename": "extensive-validation-{step}.ckpt",
        "artifact_dir": "extensive_validation",
        "registration": {
            "enabled": True,
            "artifact_dir": "registration",
            "data": {"name": "synthetic"},
            "dataset": {
                "split": "val",
                "transform_types": ["deformable"],
                "n_samples": 3,
            },
        },
        "controlled_deformation": {
            "enabled": True,
            "artifact_dir": "controlled_deformation",
            "data": {"name": "synthetic"},
            "dataset": {
                "split": "val",
                "n_samples": None,
            },
        },
    }
    checkpoint_paths = []
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeMLPHeadDiscriminator(),
    )
    trainer._trainer = type(
        "Trainer",
        (),
        {
            "default_root_dir": str(tmp_path),
            "global_step": 1000,
            "sanity_checking": False,
            "save_checkpoint": lambda _, path: checkpoint_paths.append(Path(path)),
        },
    )()
    registration_calls = []
    controlled_calls = []
    dataset_calls = []
    logged = {}

    def fake_registration_eval(**kwargs):
        registration_calls.append(kwargs)
        return {"tre_mean_mm": 2.5}

    def fake_build_dataset(**kwargs):
        dataset_calls.append(kwargs)
        return ["fixed_dataset"]

    def fake_controlled_eval(**kwargs):
        controlled_calls.append(kwargs)
        return {
            "deformations": {
                deformation_type: {
                    "mean_directed_linearity": directed_linearity,
                    "fraction_monotonically_increasing": 0.75,
                    "mean_monotonic_step_fraction": 0.9,
                    "mean_endpoint_score_delta": 0.5,
                }
                for deformation_type, directed_linearity in (
                    ("translation", 0.8),
                    ("rotation", 0.85),
                    ("nonlinear", 0.95),
                    ("nonlinear_single", 0.9),
                )
            }
        }

    monkeypatch.setattr("train.trainer.run_registration_eval", fake_registration_eval)
    monkeypatch.setattr(
        "train.trainer.build_native_positive_patch_dataset",
        fake_build_dataset,
    )
    monkeypatch.setattr(
        "train.trainer.evaluate_controlled_deformations",
        fake_controlled_eval,
    )
    trainer.log = lambda name, value, **kwargs: logged.update({name: (value, kwargs)})

    for global_step in (200, 400, 600, 800):
        trainer._trainer.global_step = global_step
        trainer._maybe_run_extensive_validation()
    assert registration_calls == []
    assert controlled_calls == []
    assert torch.isnan(
        torch.tensor(logged["val/registration_tre_mean_mm"][0])
    )

    trainer._trainer.global_step = 1000
    trainer._maybe_run_extensive_validation()

    assert checkpoint_paths == [
        tmp_path / "checkpoints" / "extensive-validation-1000.ckpt"
    ]
    assert len(registration_calls) == 1
    assert registration_calls[0]["registration_cfg"].dataset.n_samples == 3
    assert registration_calls[0]["registration_cfg"].dataset.transform_types == [
        "deformable"
    ]
    assert registration_calls[0]["data_cfg"].name == "synthetic"
    assert registration_calls[0]["seed"] == cfg.seed
    assert registration_calls[0]["model"] is trainer.discriminator
    assert registration_calls[0]["output_dir"] == (
        tmp_path
        / "extensive_validation"
        / "validation_epoch_0005_step_001000"
        / "registration"
    )
    assert len(dataset_calls) == 1
    assert dataset_calls[0]["selection_cfg"].n_samples is None
    assert len(controlled_calls) == 1
    assert controlled_calls[0]["dataset"] == ["fixed_dataset"]
    assert controlled_calls[0]["model"] is trainer.discriminator
    assert controlled_calls[0]["output_dir"] == (
        tmp_path
        / "extensive_validation"
        / "validation_epoch_0005_step_001000"
        / "controlled_deformation"
    )
    assert logged["val/registration_tre_mean_mm"][0] == 2.5
    assert logged["val/registration_tre_mean_mm"][1]["prog_bar"] is False
    assert logged["val/registration_evaluated"][0] == 1.0
    assert logged["val/controlled_deformation_evaluated"][0] == 1.0
    assert (
        logged["val/controlled_deformation_translation_directed_linearity"][0]
        == 0.8
    )
    assert (
        logged["val/controlled_deformation_rotation_directed_linearity"][0]
        == 0.85
    )
    assert (
        logged["val/controlled_deformation_nonlinear_directed_linearity"][0]
        == 0.95
    )
    assert (
        logged["val/controlled_deformation_nonlinear_single_directed_linearity"][0]
        == 0.9
    )

    cfg.train.extensive_validation.registration.enabled = False
    for global_step in (1200, 1400, 1600, 1800, 2000):
        trainer._trainer.global_step = global_step
        trainer._maybe_run_extensive_validation()
    assert len(registration_calls) == 1
    assert len(controlled_calls) == 2
    assert logged["val/registration_evaluated"][0] == 0.0
    assert logged["val/controlled_deformation_evaluated"][0] == 1.0

    cfg.train.extensive_validation.registration.enabled = True
    cfg.train.extensive_validation.controlled_deformation.enabled = False
    for global_step in (2200, 2400, 2600, 2800, 3000):
        trainer._trainer.global_step = global_step
        trainer._maybe_run_extensive_validation()
    assert len(registration_calls) == 2
    assert len(controlled_calls) == 2
    assert checkpoint_paths == [
        tmp_path / "checkpoints" / f"extensive-validation-{step}.ckpt"
        for step in (1000, 2000, 3000)
    ]
    assert logged["val/registration_evaluated"][0] == 1.0
    assert logged["val/controlled_deformation_evaluated"][0] == 0.0


def test_extensive_validation_saves_no_checkpoint_when_disabled(tmp_path):
    cfg = _trainer_cfg()
    cfg.train.extensive_validation = {
        "start_step": 1000,
        "every_n_train_steps": 1000,
        "checkpoint_dir": "checkpoints",
        "checkpoint_filename": "extensive-validation-{step}.ckpt",
        "artifact_dir": "extensive_validation",
        "registration": {"enabled": False},
        "controlled_deformation": {"enabled": False},
    }
    checkpoint_paths = []
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeMLPHeadDiscriminator(),
    )
    trainer._trainer = type(
        "Trainer",
        (),
        {
            "default_root_dir": str(tmp_path),
            "global_step": 1000,
            "sanity_checking": False,
            "save_checkpoint": lambda _, path: checkpoint_paths.append(Path(path)),
        },
    )()
    trainer.log = lambda *args, **kwargs: None

    trainer._maybe_run_extensive_validation()

    assert checkpoint_paths == []


def test_discriminator_loss_normalization_comes_from_config():
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(
            discriminator_ce_normalization="batch_size",
        ),
        discriminator=FakeMLPHeadDiscriminator(),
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
            discriminator_ce_weight=0.0,
            infonce_weight=1.5,
        ),
        discriminator=FakeMLPHeadDiscriminator(),
    )
    emb_c1 = torch.eye(2)
    emb_c2 = torch.eye(2)

    losses = trainer._compute_loss(
        logits=torch.empty(0, 1),
        labels=torch.empty(0, 1),
        batch_size=2,
        emb_c1=emb_c1,
        emb_c2=emb_c2,
        group_idx=torch.tensor([0, 0]),
        is_positive_pair=torch.tensor([True, True]),
    )

    assert losses["discriminator_loss"] is None
    assert losses["infonce_loss"] is not None
    torch.testing.assert_close(
        losses["loss"],
        1.5 * losses["infonce_loss"],
    )


def test_training_logs_deformation_stats():
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(),
        discriminator=FakeMLPHeadDiscriminator(),
    )
    logged = {}

    def capture_log_dict(values, **kwargs):
        logged.update(values)

    trainer.log_dict = capture_log_dict
    batch = {
        "deform_n_attempts": torch.tensor([1.0, 2.0]),
        "deform_failed": torch.tensor([0.0, 1.0]),
        "deform_overlap": torch.tensor([0.8, 0.0]),
        "deform_mean_tried_overlap": torch.tensor([0.8, 0.6]),
        "deform_sigma": torch.tensor([1.0, 0.0]),
        "is_positive_pair": torch.tensor([True, True]),
    }

    trainer._log_deformation_stats(batch=batch, batch_size=2)

    assert set(logged) == {
        "train/deform_n_attempts",
        "train/deform_failure_rate",
        "train/deform_overlap",
        "train/deform_mean_tried_overlap",
        "train/deform_sigma",
    }
    torch.testing.assert_close(logged["train/deform_n_attempts"], torch.tensor(1.5))
    torch.testing.assert_close(logged["train/deform_failure_rate"], torch.tensor(0.5))


def test_siglip_prediction_uses_logits_with_existing_negative_indices():
    discriminator = FakeSiglipDiscriminator()
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(),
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
        logits,
    ) = trainer._predict_pair_batch(
        c1,
        c2,
        neg_indices,
        torch.ones(3, dtype=torch.bool),
    )

    assert labels.shape == (9, 1)
    assert indices_1.tolist() == [0, 1, 2, 0, 0, 1, 1, 2, 2]
    assert indices_2.tolist() == [0, 1, 2, 1, 2, 0, 2, 0, 1]
    torch.testing.assert_close(pred_p_paired, torch.sigmoid(logits))


def test_clip_prediction_uses_range_mapped_cosine_probabilities():
    discriminator = FakeCLIPDiscriminator()
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(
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
        logits,
    ) = trainer._predict_pair_batch(
        c1,
        c2,
        neg_indices,
        torch.ones(2, dtype=torch.bool),
    )

    expected_pred = ((logits + 1.0) * 0.5).clamp(0.0, 1.0)
    torch.testing.assert_close(pred_p_paired, expected_pred)
    assert not torch.equal(pred_p_paired, torch.sigmoid(logits))


def test_clip_discriminator_requires_pure_infonce_training():
    discriminator = FakeCLIPDiscriminator()

    DiscriminatorTrainer(
        cfg=_trainer_cfg(
            discriminator_ce_weight=0.0,
            infonce_weight=1.0,
        ),
        discriminator=discriminator,
    )

    with pytest.raises(AssertionError, match="pure InfoNCE"):
        DiscriminatorTrainer(
            cfg=_trainer_cfg(
                discriminator_ce_weight=1.0,
                infonce_weight=1.0,
            ),
            discriminator=discriminator,
        )
