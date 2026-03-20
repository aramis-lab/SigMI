import hydra
import torch
import torch.nn.functional as F

from data.dataset import get_dataset, TRAIN, VAL
from discriminator.model import Discriminator


def sample_pairs(emb_1, emb_2):
    """
    first B samples are positive, stay as they are
    next B samples are negative, each sample from emb_1 is paired with a random false sample from emb_2
    """
    batch_size = emb_1.shape[0]

    # random indices for negative pairs
    random_indices = torch.randint(
        low=0, high=batch_size, size=(batch_size,), device=emb_2.device
    )

    # ensure negativity
    indices = torch.arange(batch_size, device=emb_2.device)
    same_mask = random_indices == indices
    random_indices[same_mask] = (random_indices[same_mask] + 1) % batch_size

    # full discriminator batch
    pair_emb_1 = torch.cat([emb_1, emb_1], dim=0)
    pair_emb_2 = torch.cat([emb_2, emb_2[random_indices]], dim=0)
    labels = torch.cat(
        [
            torch.ones((batch_size, 1), device=emb_1.device, dtype=emb_1.dtype),
            torch.zeros((batch_size, 1), device=emb_1.device, dtype=emb_1.dtype),
        ],
        dim=0,
    )
    return pair_emb_1, pair_emb_2, labels


def train_epoch(cfg, model, train_loader, optimizer):
    for batch in train_loader:
        c1 = batch["c1"].to(cfg.device)
        c2 = batch["c2"].to(cfg.device)

        emb_c1 = model.encode(c1)
        emb_c2 = model.encode(c2)
        pair_emb_c1, pair_emb_c2, labels = sample_pairs(emb_c1, emb_c2)
        probs = model.discriminate(pair_emb_c1, pair_emb_c2)
        loss = F.binary_cross_entropy(probs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train(cfg, model, train_loader, val_loader, optimizer):
    model = model.to(cfg.device)
    for epoch in range(cfg.train.epochs):
        model.train()
        train_epoch(cfg, model, train_loader, optimizer)
        break


def get_optimizer(cfg, model):
    if cfg.train.optimizer.type == "adam":
        return torch.optim.Adam(model.parameters(), **cfg.train.optimizer.kwargs)
    else:
        raise ValueError(f"Unsupported optimizer type: {cfg.train.optimizer.type}")


@hydra.main(version_base="1.3", config_path="config", config_name="pipeline")
def main(cfg):
    train_ds = get_dataset(cfg, TRAIN)
    val_ds = get_dataset(cfg, VAL)
    train_loader = torch.utils.data.DataLoader(
        train_ds, shuffle=True, **cfg.train.train_loader_kwargs
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        shuffle=False,
        **cfg.train.val_loader_kwargs,
    )
    model = Discriminator(cfg)
    optimizer = get_optimizer(cfg, model)

    train(
        cfg=cfg,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
    )


if __name__ == "__main__":
    main()
