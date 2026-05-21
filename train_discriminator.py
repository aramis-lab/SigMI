import shutil
import logging
from pathlib import Path

import hydra
import lightning as L
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.profilers import AdvancedProfiler
from omegaconf import OmegaConf

from data.dataset import get_train_ds, get_val_ds, create_metadata
from discriminator.model import Discriminator, log_model_info
from train.csv_logging import ResumableCSVLogger
from train.trainer import DiscriminatorTrainer
from train.local_logging import LocalCurvePlotCallback
from utils.determinism import (
    make_torch_generator,
    make_worker_init_fn,
    seed_dataset_transforms,
    seed_everything,
)
from utils.runtime import log_traceback_and_finish_wandb


logger = logging.getLogger(__name__)


# allow maths in hydra variable resolution
OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def _get_dataloaders(cfg):
    # maybe delete cache
    cache_dir = Path(cfg.data.cache.dir)
    if cfg.data.cache.force_rebuild:
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # maybe create metadata
    metadata_path = Path(cfg.data.metadata.file)
    if cfg.data.metadata.force_overwrite or not metadata_path.exists():
        create_metadata(cfg, metadata_path)

    # datasets
    configured_group_size = cfg.data.processing.grouping.group_size
    train_group_size = configured_group_size
    val_group_size = configured_group_size
    if configured_group_size == -1:
        train_group_size = cfg.train.train_loader_kwargs.batch_size
        val_group_size = cfg.train.val_loader_kwargs.batch_size
    assert (
        cfg.train.train_loader_kwargs.batch_size % train_group_size == 0
    ), f"train batch_size must be divisible by group_size ({train_group_size})"
    assert (
        cfg.train.val_loader_kwargs.batch_size % val_group_size == 0
    ), f"val batch_size must be divisible by group_size ({val_group_size})"
    train_ds = get_train_ds(
        cfg, metadata_path, split="train", group_size=train_group_size
    )
    val_ds = get_val_ds(cfg, metadata_path, split="val", group_size=val_group_size)
    seed_dataset_transforms(train_ds, seed=cfg.seed + 1000)
    seed_dataset_transforms(val_ds, seed=cfg.seed + 2000)

    # When patches_per_volume > 1, batch transforms expand each scan into
    # patches_per_volume copies, so the DataLoader must draw batch_size // patches_per_volume
    # scans to keep the model batch size equal to batch_size.
    ppv = cfg.data.patches_per_volume
    train_loader_kwargs = OmegaConf.to_container(
        cfg.train.train_loader_kwargs, resolve=True
    )
    val_loader_kwargs = OmegaConf.to_container(
        cfg.train.val_loader_kwargs, resolve=True
    )
    assert (
        train_loader_kwargs["batch_size"] % ppv == 0
    ), f"train batch_size must be divisible by patches_per_volume ({ppv})"
    assert (
        val_loader_kwargs["batch_size"] % ppv == 0
    ), f"val batch_size must be divisible by patches_per_volume ({ppv})"
    train_loader_kwargs["batch_size"] //= ppv
    val_loader_kwargs["batch_size"] //= ppv

    # dataloaders (stateful since we might checkpoint mid epoch)
    train_loader = StatefulDataLoader(
        train_ds,
        shuffle=True,
        collate_fn=train_ds.get_collate_fn(),
        generator=make_torch_generator(cfg.seed, offset=100),
        worker_init_fn=make_worker_init_fn(),
        **train_loader_kwargs,
    )
    val_loader = StatefulDataLoader(
        val_ds,
        shuffle=False,
        collate_fn=val_ds.get_collate_fn(),
        generator=make_torch_generator(cfg.seed, offset=200),
        worker_init_fn=make_worker_init_fn(),
        **val_loader_kwargs,
    )

    return train_loader, val_loader


def _get_model(cfg, output_dir):
    pytorch_module = Discriminator(cfg)
    log_model_info(
        pytorch_module,
        cfg.data.processing.patch_size,
        output_dir=output_dir,
    )
    lightning_module = DiscriminatorTrainer(cfg=cfg, discriminator=pytorch_module)
    return lightning_module


def _get_callbacks(cfg, out_dir):
    callbacks = []

    # log some progress to stdout slurm files
    progress_bar = RichProgressBar(leave=True)
    callbacks.append(progress_bar)

    # checkpointing
    checkpoint_callbacks = [
        ModelCheckpoint(
            **kwargs,
            every_n_train_steps=cfg.train.trainer_kwargs.val_check_interval,
            dirpath=out_dir / "checkpoints",
        )
        for kwargs in cfg.train.checkpoint.kwargs_list
    ]
    callbacks += checkpoint_callbacks

    # early stopping
    if cfg.train.early_stopping.enabled:
        early_stopping_callback = EarlyStopping(
            **cfg.train.early_stopping.kwargs,
        )
        callbacks.append(early_stopping_callback)

    if cfg.local_logging.curves.enabled:
        callbacks.append(LocalCurvePlotCallback(output_dir=out_dir, cfg=cfg))

    return callbacks


def _get_checkpoint(cfg, output_dir):
    # train from scratch if disabled
    if not cfg.train.resume.enabled:
        return None

    # if no modifications are needed, just return the old run's checkpoint path
    cp_path = Path(cfg.train.resume.ckpt_path)
    if not cfg.train.resume.reinit_earlystopping:
        return str(cp_path)

    # load old run's checkpoint
    cp = torch.load(cp_path, map_location="cpu", weights_only=False)

    # scrap early stopping state because they store constant patience param in there for some reason
    new_es_state = EarlyStopping(
        **cfg.train.early_stopping,
    ).state_dict()
    es_keys = [
        callback_key
        for callback_key in cp["callbacks"]
        if callback_key.startswith("EarlyStopping{")
    ]
    assert (
        len(es_keys) == 1
    ), "current implementation assumes one early stopping callback"
    cp["callbacks"][es_keys[0]] = new_es_state

    # store modified checkpoint
    new_cp_path = output_dir / "checkpoints" / "resume.ckpt"
    new_cp_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cp, new_cp_path)

    return str(new_cp_path)


def _get_wandb_logger(cfg):
    wandb_kwargs = OmegaConf.to_container(cfg.wandb, resolve=True)
    wandb_kwargs["group"] = (
        cfg.run.id
    )  # we want to set the same in validation runs later
    if cfg.train.resume.enabled and cfg.train.resume.wandb_run_id is not None:
        wandb_kwargs["id"] = cfg.train.resume.wandb_run_id
        wandb_kwargs["version"] = cfg.train.resume.wandb_run_id
        wandb_kwargs["resume"] = "must"
    elif HydraConfig.get().mode.name == "MULTIRUN":
        job_num = HydraConfig.get().job.num
        wandb_kwargs["name"] = f"{wandb_kwargs['name']}_{job_num}"
        wandb_kwargs["id"] = f"{wandb_kwargs['id']}_{job_num}"
        wandb_kwargs["version"] = wandb_kwargs["id"]

    return WandbLogger(
        **wandb_kwargs,
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def _get_loggers(cfg, output_dir):
    loggers = [_get_wandb_logger(cfg)]
    if cfg.local_logging.csv.enabled:
        loggers.append(
            ResumableCSVLogger(
                save_dir=output_dir,
                name=cfg.local_logging.csv.name,
                version="",
            )
        )
    return loggers


def _get_profiler(cfg, output_dir):
    if not cfg.train.profiler.cprofiler:
        return None

    return AdvancedProfiler(dirpath=output_dir / "profiler", filename="cprofile")


@hydra.main(version_base="1.3", config_path=str(Path(__file__).parent / "config"), config_name="pipeline")
def main(cfg):
    with log_traceback_and_finish_wandb(
        logger=logger,
        error_message=f"Training job failed | run_id={cfg.run.id}",
    ):
        seed_everything(cfg)
        torch.set_float32_matmul_precision(cfg.train.matmul_precision)

        output_dir = Path(HydraConfig.get().runtime.output_dir)

        loggers = _get_loggers(cfg, output_dir)
        train_loader, val_loader = _get_dataloaders(cfg)
        model = _get_model(cfg, output_dir)
        callbacks = _get_callbacks(cfg, output_dir)
        resume_ckpt_path = _get_checkpoint(cfg, output_dir)
        profiler = _get_profiler(cfg, output_dir)

        trainer = L.Trainer(
            **cfg.train.trainer_kwargs,
            default_root_dir=output_dir,
            callbacks=callbacks,
            logger=loggers,
            profiler=profiler,
        )
        trainer.fit(
            model=model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=resume_ckpt_path,
        )


if __name__ == "__main__":
    main()
