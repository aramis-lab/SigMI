from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from discriminator.fully_convolutional import FullyConvolutional3DSigLIP

from train.trainer import (
    DiscriminatorTrainer,
    _embedding_alignment_loss,
    _build_lr_scheduler,
    _matched_pair_cosine_similarity,
    _build_optimizer,
    _mixup_target_matrix,
    _siglip_loss,
    _infonce_loss,
    _stop_gradient_for_modalities,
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


class FakeFullyConvolutionalSigLIP(torch.nn.Module):
    def __init__(self, pi_train=0.5):
        super().__init__()
        self.encoded_batch_sizes = None
        self.register_buffer("pi_train", torch.tensor(pi_train))

    def encode_multiple(self, multiple_imgs):
        self.encoded_batch_sizes = [images.shape[0] for images in multiple_imgs]
        return tuple(
            imgs.mean(dim=(2, 3, 4), keepdim=True).repeat(1, 3, 1, 1, 1)
            for imgs in multiple_imgs
        )

    def logit(self, a, b):
        return (a[:, :1] - b[:, :1]) + 0.5

    def logit_matrix(self, a, b):
        return (a[:, None] - b[None, :])[:, :, 0] + 0.5

    def pmi(self, logits):
        return logits - torch.log(
            self.pi_train / (1.0 - self.pi_train)
        )


class AxisReferenceEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.axis = torch.nn.Parameter(
            torch.tensor([1.0, 0.0]).view(1, 2, 1, 1, 1)
        )

    def encode(self, volumes):
        return volumes * self.axis

def _trainer_cfg():
    return OmegaConf.create(
        {
            "discriminator": {"loss": "siglip"},
            "seed": 42,
            "train": {
                "mixup": {"enabled": False},
                "micro_batch_size": 2,
                "dataset_batches_per_step": {"synthetic": 1},
                "train_loader_kwargs": {
                },
                "trainer_kwargs": {},
                "optimizer": {
                    "type": "adam",
                    "head_weight_decay": 0.0,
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
                "batch_viz": {
                    "max_samples": 2,
                    "train_batches": 0,
                    "val_batches": 0,
                },
                "modality_gradients": {
                    "stop_modalities": [],
                },
                "aux_loss": {
                    "pretrained_embedding_alignment": {
                        "enabled": False,
                        "measure_cosine_similarity": False,
                        "modalities": [],
                        "weight": 1.0,
                    },
                },
                "resume": {
                    "enabled": False,
                    "model_weights_only": False,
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
        discriminator=FakeFullyConvolutionalSigLIP(),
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



def test_two_way_mixup_targets_assign_both_source_coefficients_per_column():
    targets = _mixup_target_matrix(
        alpha=torch.tensor([0.25, 0.75, 0.4, 0.6]),
        partner_indices=torch.tensor([1, 0, 3, 2]),
    )

    torch.testing.assert_close(
        targets,
        torch.tensor(
            [
                [0.25, 0.25, 0.0, 0.0],
                [0.75, 0.75, 0.0, 0.0],
                [0.0, 0.0, 0.4, 0.4],
                [0.0, 0.0, 0.6, 0.6],
            ]
        ),
    )
    torch.testing.assert_close(targets.sum(dim=0), torch.ones(4))


@torch.no_grad()
@pytest.mark.parametrize("spacing", TRAINING_SPACINGS)
def test_fully_convolutional_prediction_returns_pairwise_outputs(spacing):
    discriminator = FakeFullyConvolutionalSigLIP()
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(),
        discriminator=discriminator,
    )
    c1 = torch.randn(2, 1, 16, 16, 16) * float(spacing[0])
    c2 = torch.randn(2, 1, 16, 16, 16) * float(spacing[1])

    pred_p_paired, labels, logits = (
        trainer._predict_pair_batch(
            c1,
            c2,
            torch.eye(2),
            pi_test=trainer.pi_train,
        )
    )

    assert pred_p_paired.shape == (2, 2)
    assert labels.shape == (2, 2)
    assert logits.shape == (2, 2)
    torch.testing.assert_close(pred_p_paired, torch.sigmoid(logits))
    assert discriminator.encoded_batch_sizes == [2, 2]


def test_siglip_loss_sums_candidates_per_anchor_then_averages_anchors():
    logits = torch.tensor([[1.0], [-1.0], [0.0], [2.0], [-2.0], [0.5]])
    labels = torch.tensor([[1.0], [0.0], [1.0], [0.0], [0.0], [1.0]])

    loss, per_pair_loss = _siglip_loss(
        logits,
        labels,
        batch_size=2,
    )

    expected_per_pair = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
    )
    torch.testing.assert_close(per_pair_loss, expected_per_pair)
    torch.testing.assert_close(loss, expected_per_pair.sum() / 2)


def test_stop_gradient_for_modalities_detaches_only_selected_embedding_rows():
    embeddings = torch.randn(4, 3, 1, 1, 1, requires_grad=True)

    selected = _stop_gradient_for_modalities(
        embeddings,
        modalities=["flair", "us_0p3", "t2", "us_1p0"],
        stop_modalities=["flair", "t1", "t2"],
    )
    selected.sum().backward()

    torch.testing.assert_close(embeddings.grad[0], torch.zeros_like(embeddings[0]))
    torch.testing.assert_close(embeddings.grad[1], torch.ones_like(embeddings[1]))
    torch.testing.assert_close(embeddings.grad[2], torch.zeros_like(embeddings[2]))
    torch.testing.assert_close(embeddings.grad[3], torch.ones_like(embeddings[3]))


def test_pair_scoring_stops_encoder_gradient_for_selected_modalities():
    cfg = _trainer_cfg()
    cfg.train.modality_gradients.stop_modalities = ["flair", "t1", "t2"]
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeFullyConvolutionalSigLIP(),
    )
    c1_source = torch.tensor([1.0, 2.0], requires_grad=True)
    c2_source = torch.tensor([3.0, 4.0], requires_grad=True)
    c1 = c1_source.view(2, 1, 1, 1, 1)
    c2 = c2_source.view(2, 1, 1, 1, 1)

    logits, _ = trainer._score_pair_matrix(
        c1,
        c2,
        modalities_c1=["flair", "us_0p3"],
        modalities_c2=["t2", "us_1p0"],
    )
    logits.sum().backward()

    assert c1_source.grad[0] == 0.0
    assert c1_source.grad[1] != 0.0
    assert c2_source.grad[0] == 0.0
    assert c2_source.grad[1] != 0.0


def test_embedding_alignment_is_cosine_distance():
    student = torch.tensor([1.0, 0.0]).view(1, 2, 1, 1, 1)
    same = torch.tensor([2.0, 0.0]).view(1, 2, 1, 1, 1)
    orthogonal = torch.tensor([0.0, 3.0]).view(1, 2, 1, 1, 1)

    torch.testing.assert_close(
        _embedding_alignment_loss(student, same),
        torch.tensor(0.0),
    )
    torch.testing.assert_close(
        _embedding_alignment_loss(student, orthogonal),
        torch.tensor(1.0),
    )


def test_matched_pair_cosine_similarity_uses_corresponding_rows():
    embeddings_c1 = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0]],
    ).view(2, 2, 1, 1, 1)
    embeddings_c2 = torch.tensor(
        [[2.0, 0.0], [1.0, 1.0]],
    ).view(2, 2, 1, 1, 1)

    similarity = _matched_pair_cosine_similarity(
        embeddings_c1,
        embeddings_c2,
    )

    torch.testing.assert_close(
        similarity,
        torch.tensor((1.0 + 2.0**-0.5) / 2.0),
    )


def test_pretrained_alignment_selects_modalities_with_siglip_backpropagation():
    cfg = _trainer_cfg()
    cfg.train.modality_gradients.stop_modalities = []
    cfg.train.aux_loss.pretrained_embedding_alignment.enabled = True
    cfg.train.aux_loss.pretrained_embedding_alignment.modalities = [
        "flair",
        "t1",
        "t2",
    ]
    cfg.train.resume.enabled = True
    cfg.train.resume.model_weights_only = True
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeFullyConvolutionalSigLIP(),
    )
    trainer.set_pretrained_reference(AxisReferenceEncoder())
    volumes = (
        torch.ones(2, 1, 1, 1, 1),
        torch.ones(2, 1, 1, 1, 1),
    )
    first_student = torch.tensor(
        [[0.0, 1.0], [1.0, 0.0]],
        requires_grad=True,
    )
    second_student = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0]],
        requires_grad=True,
    )
    student_embeddings = (
        first_student.view(2, 2, 1, 1, 1),
        second_student.view(2, 2, 1, 1, 1),
    )

    loss = trainer._pretrained_alignment_distance(
        volumes=volumes,
        student_embeddings=student_embeddings,
        modalities=(["flair", "us_0p3"], ["us_1p0", "t2"]),
    )
    loss.backward()

    assert loss.item() == pytest.approx(1.0)
    assert torch.count_nonzero(first_student.grad[0]) > 0
    assert torch.count_nonzero(first_student.grad[1]) == 0
    assert torch.count_nonzero(second_student.grad[0]) == 0
    assert torch.count_nonzero(second_student.grad[1]) > 0
    assert all(
        parameter.requires_grad is False
        for parameter in trainer.pretrained_reference.parameters()
    )
    assert all(
        "pretrained_reference" not in key
        for key in trainer.state_dict()
    )


def test_pretrained_cosine_measurement_does_not_enable_auxiliary_loss():
    cfg = _trainer_cfg()
    alignment_cfg = cfg.train.aux_loss.pretrained_embedding_alignment
    alignment_cfg.measure_cosine_similarity = True
    alignment_cfg.modalities = ["flair"]
    cfg.train.resume.enabled = True
    cfg.train.resume.model_weights_only = True
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeFullyConvolutionalSigLIP(),
    )
    trainer.set_pretrained_reference(AxisReferenceEncoder())
    student = torch.tensor([0.0, 1.0], requires_grad=True).view(
        1, 2, 1, 1, 1
    )

    distance = trainer._pretrained_alignment_distance(
        volumes=(torch.ones(1, 1, 1, 1, 1),),
        student_embeddings=(student,),
        modalities=(["flair"],),
    )

    assert alignment_cfg.enabled is False
    assert distance.item() == pytest.approx(1.0)


@pytest.mark.parametrize("objective", ["siglip", "infonce"])
def test_training_step_returns_constant_microbatch_contrastive_loss(objective):
    cfg = _trainer_cfg()
    cfg.discriminator.loss = objective
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeFullyConvolutionalSigLIP(),
    )
    logged = {}

    def capture_log(name, value, **kwargs):
        logged[name] = value

    trainer.log = capture_log
    batch = {
        "dataset_name": "synthetic",
        "c1": torch.tensor([1.0, 2.0]).view(2, 1, 1, 1, 1),
        "c2": torch.tensor([1.5, 2.5]).view(2, 1, 1, 1, 1),
        "id": torch.tensor([0, 1]),
        "mixup_alpha": torch.ones(2),
        "mixup_partner_index": torch.arange(2),
        "source_volume_count": torch.tensor([2, 2]),
        "modality_c1": ["c1", "c1"],
        "modality_c2": ["c2", "c2"],
    }

    loss = trainer.training_step(batch=batch, batch_idx=0)

    logits, _ = trainer._score_pair_matrix(batch["c1"], batch["c2"])
    expected_loss = (
        _infonce_loss(logits, torch.eye(2), 2)[0]
        if objective == "infonce" else _siglip_loss(logits, torch.eye(2), 2)[0]
    )
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(loss, logged[f"train/{objective}_loss"])
    assert set(logged) == {
        f"train/{objective}_loss",
        f"train/synthetic/{objective}_loss",
        "train/matched_pair_cosine_similarity",
        "train/synthetic/matched_pair_cosine_similarity",
        "train/aux_loss/pretrained_embedding_alignment",
        "train/synthetic/aux_loss/pretrained_embedding_alignment",
        "train/loss",
        "train/synthetic/loss",
        "train/source_volume_count",
        "train/synthetic/source_volume_count",
        "train/patches_per_volume",
        "train/synthetic/patches_per_volume",
        "train/mixup_alpha",
        "train/synthetic/mixup_alpha",
    }
    assert logged["train/source_volume_count"] == 2.0
    assert logged["train/patches_per_volume"] == 1.0
    assert logged["train/synthetic/patches_per_volume"] == 1.0


def test_training_step_uses_two_way_soft_targets_with_constant_prior():
    cfg = _trainer_cfg()
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeFullyConvolutionalSigLIP(),
    )
    logged = {}
    trainer.log = lambda name, value, **kwargs: logged.update({name: value})
    batch = {
        "dataset_name": "synthetic",
        "c1": torch.tensor([1.0, 2.0]).view(2, 1, 1, 1, 1),
        "c2": torch.tensor([2.25, 1.75]).view(2, 1, 1, 1, 1),
        "id": torch.tensor([10, 10]),
        "mixup_alpha": torch.full((2,), 0.25),
        "mixup_partner_index": torch.tensor([1, 0]),
        "source_volume_count": torch.tensor([1, 1]),
        "modality_c1": ["c1", "c1"],
        "modality_c2": ["c2", "c2"],
    }

    loss = trainer.training_step(batch=batch, batch_idx=0)

    assert float(logged["train/mixup_alpha"]) == pytest.approx(0.25)
    torch.testing.assert_close(
        trainer.discriminator.pi_train,
        torch.tensor(0.5),
    )
    expected_logits = torch.tensor(
        [[-0.75, -0.25], [0.25, 0.75]]
    )
    expected_labels = torch.tensor(
        [[0.25, 0.75], [0.75, 0.25]]
    )
    expected_loss, _ = _siglip_loss(
        expected_logits,
        expected_labels,
        batch_size=2,
    )
    torch.testing.assert_close(loss, expected_loss)


@pytest.mark.parametrize("objective", ["siglip", "infonce"])
def test_validation_progress_bar_shows_auroc_instead_of_contrastive_loss(objective):
    cfg = _trainer_cfg()
    cfg.discriminator.loss = objective
    trainer = DiscriminatorTrainer(
        cfg=cfg,
        discriminator=FakeFullyConvolutionalSigLIP(),
    )
    logged_kwargs = {}

    def capture_log(name, value, **kwargs):
        logged_kwargs[name] = kwargs

    trainer.log = capture_log
    trainer._trainer = type("Trainer", (), {"sanity_checking": False})()
    batch = {
        "c1": torch.tensor([1.0, 2.0]).view(2, 1, 1, 1, 1),
        "c2": torch.tensor([1.5, 2.5]).view(2, 1, 1, 1, 1),
        "spacing": torch.ones(2, 3),
    }

    loss = trainer.validation_step(batch=batch, batch_idx=0)
    _, labels, logits = trainer._predict_pair_batch(batch["c1"], batch["c2"], torch.eye(2), 0.5)
    expected_loss = (
        _infonce_loss(logits, labels, 2)[0]
        if objective == "infonce" else _siglip_loss(logits, labels, 2)[0]
    )
    torch.testing.assert_close(loss, expected_loss)

    assert logged_kwargs[f"val/{objective}_loss"]["prog_bar"] is False
    assert logged_kwargs["val/auroc"]["prog_bar"] is True


def test_validation_hydra_log_shows_auroc_instead_of_siglip_loss(caplog):
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(),
        discriminator=FakeFullyConvolutionalSigLIP(),
    )
    trainer._trainer = type(
        "Trainer",
        (),
        {
            "sanity_checking": False,
            "global_step": 2000,
            "callback_metrics": {
                "train/siglip_loss": torch.tensor(0.1234),
                "val/siglip_loss": torch.tensor(0.4321),
                "val/auroc": torch.tensor(0.9877),
                "val/registration_tre_mean_mm": torch.tensor(2.3456),
            },
        },
    )()

    with caplog.at_level("INFO", logger="train.trainer"):
        trainer.on_validation_end()

    assert (
        "val at step 002000 | train/siglip_loss: 0.1234 | val/auroc: 0.9877 | "
        "val/registration_tre_mean_mm: 2.3456"
        in caplog.messages
    )
    assert all("val/siglip_loss" not in message for message in caplog.messages)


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
        discriminator=FakeFullyConvolutionalSigLIP(),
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
        discriminator=FakeFullyConvolutionalSigLIP(),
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



def test_prediction_materializes_all_negative_pairs():
    discriminator = FakeFullyConvolutionalSigLIP()
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(),
        discriminator=discriminator,
    )
    c1 = torch.tensor([1.0, 2.0, 3.0]).view(3, 1, 1, 1, 1)
    c2 = torch.tensor([10.0, 20.0, 30.0]).view(3, 1, 1, 1, 1)

    pred_p_paired, labels, logits = trainer._predict_pair_batch(
        c1,
        c2,
        torch.eye(3),
        pi_test=trainer.pi_train,
    )

    assert labels.shape == (3, 3)
    assert logits.shape == (3, 3)
    torch.testing.assert_close(pred_p_paired, torch.sigmoid(logits))


def test_prediction_rebases_pmi_to_the_requested_test_prior():
    discriminator = FakeFullyConvolutionalSigLIP(pi_train=0.25)
    trainer = DiscriminatorTrainer(
        cfg=_trainer_cfg(),
        discriminator=discriminator,
    )
    c1 = torch.tensor([1.0, 2.0]).view(2, 1, 1, 1, 1)
    c2 = torch.tensor([1.5, 2.5]).view(2, 1, 1, 1, 1)
    pi_test = 0.5

    pred_p_paired, _, balanced_logits = trainer._predict_pair_batch(
        c1,
        c2,
        torch.eye(2),
        pi_test=pi_test,
    )
    training_logits = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    expected_pmi = discriminator.pmi(training_logits)

    torch.testing.assert_close(balanced_logits, expected_pmi)
    torch.testing.assert_close(pred_p_paired, torch.sigmoid(expected_pmi))


def test_optimizer_does_not_decay_calibration_head():
    cfg = _trainer_cfg()
    cfg.train.optimizer.kwargs.weight_decay = 1e-5
    model = FullyConvolutional3DSigLIP(8, 31, 10.0, True, -3.43, True)
    trainer = DiscriminatorTrainer(cfg=cfg, discriminator=model)
    optimizer = trainer.configure_optimizers()
    head_before = [model.siglip_log_temp.detach().clone(), model.siglip_bias.detach().clone()]
    encoder_before = model.embedding_projection.weight.detach().clone()
    for parameter in model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    assert optimizer.param_groups[0]["weight_decay"] == 1e-5
    assert optimizer.param_groups[1]["weight_decay"] == 0.0
    assert torch.equal(model.siglip_log_temp, head_before[0])
    assert torch.equal(model.siglip_bias, head_before[1])
    assert not torch.equal(model.embedding_projection.weight, encoder_before)



def test_infonce_matches_symmetric_cross_entropy_and_gradients():
    logits = torch.tensor([[2.0, -1.0, 0.5], [0.1, 1.0, -0.4], [-0.8, 0.3, 1.5]], requires_grad=True)
    loss, per_pair = _infonce_loss(logits, torch.eye(3), 3)
    targets = torch.arange(3)
    expected = 0.5 * (
        torch.nn.functional.cross_entropy(logits, targets)
        + torch.nn.functional.cross_entropy(logits.T, targets)
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(per_pair.sum() / 3, loss)
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits, retain_graph=True)[0],
        torch.autograd.grad(expected, logits)[0],
    )
    transposed_loss, _ = _infonce_loss(logits.T, torch.eye(3), 3)
    torch.testing.assert_close(loss, transposed_loss)


def test_infonce_rejects_mixup_and_soft_targets():
    cfg = _trainer_cfg()
    cfg.discriminator.loss = "infonce"
    cfg.train.mixup.enabled = True
    with pytest.raises(AssertionError, match="mixup"):
        DiscriminatorTrainer(cfg, FakeFullyConvolutionalSigLIP())
    with pytest.raises(AssertionError):
        _infonce_loss(torch.zeros(2, 2), torch.full((2, 2), 0.5), 2)


def test_infonce_prediction_skips_prior_correction():
    cfg = _trainer_cfg()
    cfg.discriminator.loss = "infonce"
    trainer = DiscriminatorTrainer(cfg, FakeFullyConvolutionalSigLIP(pi_train=0.25))
    c1 = torch.tensor([1.0, 2.0]).view(2, 1, 1, 1, 1)
    c2 = torch.tensor([1.5, 3.0]).view(2, 1, 1, 1, 1)
    raw_logits, _ = trainer._score_pair_matrix(c1, c2)
    for prior in (0.25, 0.5):
        probabilities, labels, logits = trainer._predict_pair_batch(c1, c2, torch.eye(2), prior)
        torch.testing.assert_close(logits, raw_logits)
        torch.testing.assert_close(probabilities, 0.5 * (logits.softmax(0) + logits.softmax(1)))
        torch.testing.assert_close(trainer._contrastive_loss(logits, labels, 2)[0], _infonce_loss(logits, labels, 2)[0])


def test_infonce_optimizer_updates_temperature_without_bias():
    cfg = _trainer_cfg()
    cfg.discriminator.loss = "infonce"
    model = FullyConvolutional3DSigLIP(8, 2, 10.0, True, -3.43, True, loss="infonce")
    trainer = DiscriminatorTrainer(cfg, model)
    optimizer = trainer.configure_optimizers()
    first = torch.randn(3, 8, 1, 1, 1)
    second = torch.randn_like(first)
    logits = model.logit_matrix(first, second).reshape(3, 3)
    before = model.siglip_log_temp.detach().clone()
    trainer._contrastive_loss(logits, torch.eye(3), 3)[0].backward()
    assert model.siglip_log_temp.grad.abs() > 0
    optimizer.step()
    assert not torch.equal(before, model.siglip_log_temp)
    assert optimizer.param_groups[1]["params"] == [model.siglip_log_temp]
