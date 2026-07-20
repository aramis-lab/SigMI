from pathlib import Path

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
    assert registration_data.n_samples == 3
    assert registration_data.transform_types == ["deformable"]
    assert registration_data.output_dir.endswith("/registration_synthetic/synthetic/val")
    assert cfg.train.registration.metric.name == "deepmi"
    assert cfg.train.registration.metric.loss_mode == "sliding_window"
    assert cfg.train.registration.metric.sliding_window.stride == [24, 24, 24]
    assert cfg.train.registration.metric.sliding_window.sampling_mode == "full"
    assert cfg.train.registration.solver.name == "locor"
    assert cfg.train.registration.visualization.max_samples == 3
    assert cfg.eval.cbr.data.name == "synthetic"
    assert cfg.eval.km.data.name == "synthetic"
    assert cfg.eval.registration.data.name == "upenn-gbm"
    assert cfg.eval.registration.data.registration_synthetic.output_dir.endswith(
        "/registration_synthetic/upenn-gbm/val"
    )
    assert "data" not in cfg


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
