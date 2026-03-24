import lightning as L
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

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
            torch.ones((batch_size,), device=emb_1.device, dtype=torch.long),
            torch.zeros((batch_size,), device=emb_1.device, dtype=torch.long),
        ],
        dim=0,
    )
    return pair_emb_1, pair_emb_2, labels, emb_1_indices, emb_2_indices


class DiscriminatorTrainer(L.LightningModule):
    def __init__(self, cfg, discriminator):
        super().__init__()
        self.cfg = cfg
        self.discriminator = discriminator
        self.eval_rg = None
        self.fixed_val_batch = None

    def _build_fixed_val_batch(self):
        val_dataloaders = self.trainer.val_dataloaders
        val_loader = (
            val_dataloaders[0] if isinstance(val_dataloaders, list) else val_dataloaders
        )
        assert val_loader is not None, "Validation DataLoader is required"
        val_dataset = val_loader.dataset

        n_positive = self.cfg.train.fixed_val_logging.n_positive_examples
        n_negative = self.cfg.train.fixed_val_logging.n_negative_examples
        assert (
            n_positive == n_negative
        ), "Fixed validation logging expects equal positive and negative example counts"
        assert (
            len(val_dataset) >= n_positive
        ), "Validation set is too small for fixed logging examples"

        sample_indices = torch.arange(n_positive)
        fixed_samples = [val_dataset[int(sample_idx)] for sample_idx in sample_indices]
        self.fixed_val_batch = default_collate(fixed_samples)

    @property
    def wandb_run(self):
        return self.logger.experiment

    def _shared_step(self, batch, rg=None):
        c1 = batch["c1"]
        c2 = batch["c2"]

        emb_c1 = self.discriminator.encode(c1)
        emb_c2 = self.discriminator.encode(c2)
        pair_emb_c1, pair_emb_c2, labels, emb_1_indices, emb_2_indices = _sample_pairs(
            emb_c1, emb_c2, rg=rg
        )
        logits = self.discriminator.discriminate(pair_emb_c1, pair_emb_c2)
        samplewise_ce_loss = F.cross_entropy(logits, labels, reduction="none")
        ce_loss = samplewise_ce_loss.mean()
        probs = F.softmax(logits, dim=1)[:, 1]

        samplewise_info = {
            "indices_1": emb_1_indices.detach().cpu(),
            "indices_2": emb_2_indices.detach().cpu(),
            "metrics": {
                "label": labels.detach().cpu(),
                "p_paired": probs.detach().cpu(),
                "ce_loss": samplewise_ce_loss.detach().cpu(),
            },
        }
        return ce_loss, samplewise_info

    def on_validation_epoch_start(self):
        # deterministic pairing within each eval epoch
        self.eval_rg = torch.Generator(device=self.device)
        self.eval_rg.manual_seed(self.cfg.seed)

        # fixed batch for viz
        if self.fixed_val_batch is None:
            self._build_fixed_val_batch()

    def training_step(self, batch, batch_idx):
        assert (
            batch["c1"].shape[0] > 1
        ), "Batch size must be greater than 1 for discriminator training"
        batch_size = batch["c1"].shape[0]

        ce_loss, _ = self._shared_step(batch)

        self.log(
            "train/ce_loss",
            ce_loss,
            on_step=True,
            on_epoch=True,
            logger=True,
            batch_size=batch_size,
        )

        return ce_loss

    def validation_step(self, batch, batch_idx):
        batch_size = batch["c1"].shape[0]
        ce_loss, _ = self._shared_step(batch, rg=self.eval_rg)

        self.log(
            "val/ce_loss",
            ce_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        return ce_loss

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return

        fixed_batch = {
            "c1": self.fixed_val_batch["c1"].to(self.device),
            "c2": self.fixed_val_batch["c2"].to(self.device),
        }

        with torch.no_grad():
            _, samplewise_info = self._shared_step(fixed_batch, rg=self.eval_rg)

        log_batch_viz(
            samplewise_info=samplewise_info,
            batch=fixed_batch,
            key="val/fixed_batch_viz",
            wandb_run=self.wandb_run,
            lightning_global_step=self.global_step,
        )

    def configure_optimizers(self):
        if self.cfg.train.optimizer.type == "adam":
            return torch.optim.Adam(
                self.discriminator.parameters(),
                **self.cfg.train.optimizer.kwargs,
            )
        raise ValueError(f"Unsupported optimizer type: {self.cfg.train.optimizer.type}")
