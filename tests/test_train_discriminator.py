from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from train_discriminator import _get_callbacks


def test_default_config_resolves_validation_sampling_and_schedule():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    assert cfg.train.effective_val_batch_size == (
        cfg.train.val_loader_kwargs.batch_size
        * cfg.train.val_patches_per_volume
    )
    assert cfg.train.val_loader_kwargs.batch_size == (
        2 * cfg.train.data.processing.spacing.val.num_spacings
    )
    assert cfg.train.data.processing.spacing.val.pixdim_min == [0.75, 0.75, 0.75]
    assert cfg.train.data.processing.spacing.val.pixdim_max == [5.0, 5.0, 5.0]
    assert cfg.train.data.processing.spacing.val.num_spacings == 8
    assert cfg.train.val_patches_per_volume == 8
    assert cfg.train.num_validation_epochs == 100
    assert cfg.train.trainer_kwargs.val_check_interval == (
        cfg.train.checkpoint.every_n_train_steps
        * cfg.train.trainer_kwargs.accumulate_grad_batches
    )
    assert cfg.train.checkpoint.every_n_train_steps == (
        cfg.train.trainer_kwargs.max_steps // cfg.train.num_validation_epochs
    )
    assert cfg.train.registration.every_n_validation_epochs == 5
    registration_data = cfg.train.registration.data.registration_synthetic
    assert registration_data.n_samples == 10
    assert registration_data.transform_types == ["deformable"]
    assert registration_data.output_dir.endswith("/registration_synthetic/synthetic/val")
    assert cfg.train.registration.metric.name == "deepmi"
    assert cfg.train.registration.metric.loss_mode == "sliding_window"
    assert cfg.train.registration.metric.sliding_window.stride == [24, 24, 24]
    assert cfg.train.registration.metric.sliding_window.sampling_mode == "full"
    assert cfg.train.registration.solver.name == "locor"
    assert cfg.train.registration.visualization.max_samples == 10
    assert cfg.eval.cbr.data.name == "synthetic"
    assert cfg.eval.km.data.name == "synthetic"
    assert cfg.eval.registration.data.name == "upenn-gbm"
    assert cfg.eval.registration.data.registration_synthetic.output_dir.endswith(
        "/registration_synthetic/upenn-gbm/val"
    )
    assert "data" not in cfg


@pytest.mark.parametrize(
    (
        "ablation",
        "encoder_type",
        "embedding_dim",
        "optimizer_type",
        "weight_decay",
        "scheduler_type",
    ),
    [
        ("baseline", "resnet18", 256, "adam", 1e-5, "none"),
        ("encoder_resnet10", "resnet10", 256, "adam", 1e-5, "none"),
        ("embedding_dim128", "resnet18", 128, "adam", 1e-5, "none"),
        ("cosine_decay", "resnet18", 256, "adam", 1e-5, "cosine_annealing"),
        ("adamw_weight_decay_0p1", "resnet18", 256, "adamw", 0.1, "none"),
    ],
)
def test_training_rough_idea_ablations_change_only_the_selected_factor(
    ablation,
    encoder_type,
    embedding_dim,
    optimizer_type,
    weight_decay,
    scheduler_type,
):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "+ablations/deformation_augmentation_joint=no_deformation",
                f"+ablations/training_rough_ideas={ablation}",
                "train.trainer_kwargs.max_steps=100000",
            ],
        )
    OmegaConf.resolve(cfg)

    assert cfg.discriminator.encoder.type == encoder_type
    assert cfg.discriminator.embedding_dim == embedding_dim
    assert cfg.train.optimizer.type == optimizer_type
    assert cfg.train.optimizer.kwargs.lr == pytest.approx(1e-4)
    assert cfg.train.optimizer.kwargs.weight_decay == pytest.approx(weight_decay)
    assert cfg.train.lr_scheduler.type == scheduler_type
    assert cfg.train.lr_scheduler.interval == "step"
    assert cfg.train.lr_scheduler.frequency == 1
    assert cfg.train.lr_scheduler.kwargs.T_max == 100000
    assert cfg.train.lr_scheduler.kwargs.eta_min == pytest.approx(1e-6)
    assert cfg.train.data.processing.deformation_augmentation_joint.affine.enabled is False
    assert (
        cfg.train.data.processing.deformation_augmentation_joint.non_linear.enabled
        is False
    )
    assert cfg.train.registration.data.registration_synthetic.n_samples == 10


def test_registration_checkpoint_uses_default_checkpoint_cadence(tmp_path):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    callbacks = _get_callbacks(cfg, tmp_path)
    registration_checkpoint = next(
        callback
        for callback in callbacks
        if getattr(callback, "monitor", None) == "val/registration_tre_mean_mm"
    )

    assert registration_checkpoint._every_n_train_steps == (
        cfg.train.checkpoint.every_n_train_steps
    )
