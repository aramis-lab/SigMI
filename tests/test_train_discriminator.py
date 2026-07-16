from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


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
        2 * cfg.data.processing.spacing.val.num_spacings
    )
    assert cfg.data.processing.spacing.val.pixdim_min == [0.75, 0.75, 0.75]
    assert cfg.data.processing.spacing.val.pixdim_max == [5.0, 5.0, 5.0]
    assert cfg.data.processing.spacing.val.num_spacings == 8
    assert cfg.train.val_patches_per_volume == 8
    assert cfg.train.num_validation_epochs == 100
    assert cfg.train.trainer_kwargs.val_check_interval == (
        cfg.train.checkpoint.every_n_train_steps
        * cfg.train.trainer_kwargs.accumulate_grad_batches
    )
    assert cfg.train.checkpoint.every_n_train_steps == (
        cfg.train.trainer_kwargs.max_steps // cfg.train.num_validation_epochs
    )
