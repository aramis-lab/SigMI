import wandb
import torch
import torch.nn.functional as F
from collections import defaultdict
from tqdm.auto import tqdm

from train.log import log_batch_viz


def _sample_pairs(emb_1, emb_2, rg=None):
    """
    first B samples are positive, stay as they are
    next B samples are negative, each sample from emb_1 is paired with a random false sample from emb_2
    """
    batch_size = emb_1.shape[0]

    # create deranged indices
    indices = torch.arange(batch_size, device=emb_2.device)
    while True:
        rg_kwarg = {} if rg is None else {"generator": rg}
        deranged_indices = torch.randperm(batch_size, device=emb_2.device, **rg_kwarg)
        if not torch.any(indices == deranged_indices):
            break

    # full discriminator batch
    emb_1_indices = torch.cat([indices, indices], dim=0)
    emb_2_indices = torch.cat([indices, deranged_indices], dim=0)
    pair_emb_1 = emb_1[emb_1_indices]
    pair_emb_2 = emb_2[emb_2_indices]
    labels = torch.cat(
        [
            torch.ones((batch_size, 1), device=emb_1.device, dtype=emb_1.dtype),
            torch.zeros((batch_size, 1), device=emb_1.device, dtype=emb_1.dtype),
        ],
        dim=0,
    )
    return pair_emb_1, pair_emb_2, labels, emb_1_indices, emb_2_indices


def _train_step(cfg, batch, model, optimizer, verbose_samplewise=False):
    c1 = batch["c1"].to(cfg.device)
    c2 = batch["c2"].to(cfg.device)

    # forward
    emb_c1 = model.encode(c1)
    emb_c2 = model.encode(c2)
    pair_emb_c1, pair_emb_c2, labels, emb_1_indices, emb_2_indices = _sample_pairs(
        emb_c1, emb_c2
    )
    probs = model.discriminate(pair_emb_c1, pair_emb_c2)
    samplewise_bce_loss = F.binary_cross_entropy(probs, labels, reduction="none")
    bce_loss = samplewise_bce_loss.mean()

    # optim step
    optimizer.zero_grad()
    bce_loss.backward()
    optimizer.step()

    metrics = {"bce_loss": bce_loss.item()}

    # verbose info for logging / viz
    samplewise_info = {
        "indices_1": emb_1_indices.cpu(),
        "indices_2": emb_2_indices.cpu(),
        "metrics": {
            "label": labels.cpu(),
            "p_paired": probs.detach().cpu(),
            "bce_loss": samplewise_bce_loss.detach().cpu(),
        },
    }

    return metrics, samplewise_info


def _train_epoch(cfg, model, train_loader, optimizer, epoch, global_step):
    model.train()
    epoch_train_metrics = defaultdict(list)
    iter_pbar = tqdm(
        enumerate(train_loader),
        total=len(train_loader),
        desc=f"Epoch {epoch}/{cfg.train.epochs - 1}",
        unit="batch",
        leave=False,
    )
    for batch_idx, batch in iter_pbar:
        train_metrics, _ = _train_step(cfg, batch, model, optimizer)
        for k, v in train_metrics.items():
            epoch_train_metrics[k].append(v)

        # iteration level logging
        iter_pbar.set_postfix(bce_loss=f"{train_metrics['bce_loss']:.4f}")
        if batch_idx % cfg.train.logging.train_batch_interval == 0:
            wandb.log(
                {f"train_iter/{k}": v for k, v in train_metrics.items()},
                step=global_step,
            )

        global_step += 1

    epoch_train_metrics = {k: sum(v) / len(v) for k, v in epoch_train_metrics.items()}

    return global_step, epoch_train_metrics


def _val_step(cfg, rg, batch, model):
    c1 = batch["c1"].to(cfg.device)
    c2 = batch["c2"].to(cfg.device)

    # forward
    emb_c1 = model.encode(c1)
    emb_c2 = model.encode(c2)
    pair_emb_c1, pair_emb_c2, labels, emb_1_indices, emb_2_indices = _sample_pairs(
        emb_c1, emb_c2, rg=rg
    )
    probs = model.discriminate(pair_emb_c1, pair_emb_c2)
    samplewise_bce_loss = F.binary_cross_entropy(probs, labels, reduction="none")
    bce_loss = samplewise_bce_loss.mean()

    metrics = {"bce_loss": bce_loss.item()}

    # verbose info for logging / viz
    samplewise_info = {
        "indices_1": emb_1_indices.cpu(),
        "indices_2": emb_2_indices.cpu(),
        "metrics": {
            "label": labels.cpu(),
            "p_paired": probs.detach().cpu(),
            "bce_loss": samplewise_bce_loss.detach().cpu(),
        },
    }

    return metrics, samplewise_info


def _val_epoch(cfg, model, val_loader, epoch, global_step):
    model.eval()

    # we want deterministic pairing independent of batch size etc.
    # but not always they same pairs for each batch
    eval_rg = torch.Generator(device=cfg.device)
    eval_rg.manual_seed(cfg.seed)

    epoch_val_metrics = defaultdict(list)
    iter_pbar = tqdm(
        enumerate(val_loader),
        total=len(val_loader),
        desc=f"Eval Epoch {epoch}/{cfg.train.epochs - 1}",
        unit="batch",
        leave=False,
    )
    with torch.no_grad():
        for batch_idx, batch in iter_pbar:
            val_metrics, samplewise_info = _val_step(cfg, eval_rg, batch, model)
            for k, v in val_metrics.items():
                epoch_val_metrics[k].append(v)

            iter_pbar.set_postfix(bce_loss=f"{val_metrics['bce_loss']:.4f}")

            # iteration level logging
            if batch_idx == 0:
                log_batch_viz(
                    samplewise_info=samplewise_info,
                    batch=batch,
                    global_step=global_step,
                    key="val_epoch/first_batch_viz",
                )

    epoch_val_metrics = {k: sum(v) / len(v) for k, v in epoch_val_metrics.items()}

    return epoch_val_metrics


def train(cfg, model, train_loader, val_loader, optimizer):
    assert (
        train_loader.batch_size > 1
    ), "Batch size must be greater than 1 for discriminator training"

    model = model.to(cfg.device)

    global_step = 0
    epoch_pbar = tqdm(range(cfg.train.epochs), desc="Epochs", unit="epoch")
    for epoch in epoch_pbar:
        # train epoch
        global_step, epoch_train_metrics = _train_epoch(
            cfg=cfg,
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
        )

        # log train epoch
        wandb.log({"epoch": epoch}, step=global_step)
        wandb.log(
            {f"train_epoch/{k}": v for k, v in epoch_train_metrics.items()},
            step=global_step,
        )
        epoch_pbar.set_postfix({k: f"{v:.4f}" for k, v in epoch_train_metrics.items()})

        if epoch % cfg.train.val_interval == 0:
            # eval epoch
            epoch_val_metrics = _val_epoch(
                cfg=cfg,
                model=model,
                val_loader=val_loader,
                epoch=epoch,
                global_step=global_step,
            )

            # log eval epoch
            wandb.log(
                {f"val_epoch/{k}": v for k, v in epoch_val_metrics.items()},
                step=global_step,
            )
