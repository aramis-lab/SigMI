import hydra
import torch
import wandb
from omegaconf import OmegaConf

from data.dataset import get_dataset
from discriminator.model import Discriminator
from train.train import train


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
    return Discriminator(cfg)


def get_optimizer(cfg, model):
    if cfg.train.optimizer.type == "adam":
        return torch.optim.Adam(model.parameters(), **cfg.train.optimizer.kwargs)
    else:
        raise ValueError(f"Unsupported optimizer type: {cfg.train.optimizer.type}")


@hydra.main(version_base="1.3", config_path="config", config_name="pipeline")
def main(cfg):
    wandb.init(
        **cfg.wandb,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    train_loader, val_loader = get_dataloaders(cfg)
    model = get_model(cfg)
    optimizer = get_optimizer(cfg, model)

    train(
        cfg=cfg,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
    )

    wandb.finish()


if __name__ == "__main__":
    main()
