from pathlib import Path

import hydra
import lightning as L
import torch
import wandb
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf

from data.dataset import get_dataset
from discriminator.model import Discriminator
from train.trainer import DiscriminatorTrainer


# allow maths in hydra variable resolution
OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def get_dataloaders(cfg):
    train_ds = get_dataset(cfg, "train")
    val_ds = get_dataset(cfg, "val")
    train_loader = torch.utils.data.DataLoader(
        train_ds, shuffle=True, **cfg.train.train_loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        shuffle=False,
        **cfg.train.val_loader_kwargs,
    )
    return train_loader, val_loader


def get_model(cfg):
    pytorch_module = Discriminator(cfg)
    lightning_module = DiscriminatorTrainer(cfg=cfg, discriminator=pytorch_module)
    return lightning_module


def get_callbacks(cfg, out_dir):
    progress_bar = RichProgressBar(
        leave=True
    )  # this logs some progress in the submitit stdout files
    checkpoint_callback = ModelCheckpoint(
        **cfg.train.checkpoint,
        dirpath=out_dir / "checkpoints",
    )
    early_stopping_callback = EarlyStopping(
        **cfg.train.early_stopping,
    )
    return [progress_bar, checkpoint_callback, early_stopping_callback]


@hydra.main(version_base="1.3", config_path="config", config_name="pipeline")
def main(cfg):
    torch.set_float32_matmul_precision(cfg.train.matmul_precision)
    output_dir = Path(HydraConfig.get().runtime.output_dir)

    wandb_logger = WandbLogger(
        **cfg.wandb,
        dir=str(output_dir / "wandb"),
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    train_loader, val_loader = get_dataloaders(cfg)
    model = get_model(cfg)
    callbacks = get_callbacks(cfg, output_dir)

    trainer = L.Trainer(
        **cfg.train.trainer_kwargs,
        default_root_dir=output_dir,
        callbacks=callbacks,
        logger=wandb_logger,
    )
    trainer.fit(
        model=model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )

    wandb.finish()


if __name__ == "__main__":
    main()
