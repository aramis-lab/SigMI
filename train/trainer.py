import logging

import lightning as L
import torch
import torch.nn.functional as F
from torchmetrics.classification import BinaryAccuracy, BinaryPrecision, BinaryRecall

from train.log import (
    compute_batch_intensity_stats,
    log_batch_sanity_images,
    log_batch_viz,
)
from discriminator.model import Discriminator
from train.gradients import discriminator_gradient_norms

logger = logging.getLogger(__name__)


def _build_pairs(emb_1, emb_2, neg_indices):
    """
    first B samples are positive, stay as they are
    next B samples are negative, each sample from emb_1 is paired using the
    precomputed negative index from the batch transform
    """
    batch_size = emb_1.shape[0]
    indices = torch.arange(batch_size, device=emb_2.device)
    neg_indices = neg_indices.to(device=emb_2.device, dtype=torch.long)

    # full discriminator batch
    emb_1_indices = torch.cat([indices, indices], dim=0)
    emb_2_indices = torch.cat([indices, neg_indices], dim=0)
    pair_emb_1 = emb_1[emb_1_indices]
    pair_emb_2 = emb_2[emb_2_indices]
    labels = torch.cat(
        [
            torch.ones((batch_size, 1), device=emb_1.device, dtype=torch.float32),
            torch.zeros((batch_size, 1), device=emb_1.device, dtype=torch.float32),
        ],
        dim=0,
    )
    return pair_emb_1, pair_emb_2, labels, emb_1_indices, emb_2_indices


class DiscriminatorTrainer(L.LightningModule):
    def __init__(self, cfg, discriminator: Discriminator):
        super().__init__()
        self.cfg = cfg
        self.discriminator = discriminator
        self.train_batch_iteration = 0
        self.val_batch_iteration = 0

        self.val_accuracy = BinaryAccuracy()
        self.val_precision = BinaryPrecision()
        self.val_recall = BinaryRecall()

        assert cfg.train.train_loader_kwargs.batch_size > 1, "batch size must be > 1"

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
        fixed_batch = val_dataset.get_collate_fn()(fixed_samples)
        return fixed_batch

    @property
    def wandb_run(self):
        return self.logger.experiment

    def _maybe_log_batch_sanity(self, batch, split):
        if split == "train":
            self.train_batch_iteration += 1
            interval = self.cfg.train.batch_sanity.train_interval
            iteration = self.train_batch_iteration
        else:
            self.val_batch_iteration += 1
            interval = self.cfg.train.batch_sanity.val_interval
            iteration = self.val_batch_iteration

        if interval <= 0 or iteration % interval != 0:
            return

        batch_size = batch["c1"].shape[0]
        intensity_stats = compute_batch_intensity_stats(batch)
        stats_to_log = {
            f"batch_sanity/{split}/{stat_name}": stat_value
            for stat_name, stat_value in intensity_stats.items()
        }
        self.log_dict(
            stats_to_log,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )

        log_batch_sanity_images(
            batch=batch,
            key_prefix=f"batch_sanity/{split}",
            max_samples=self.cfg.train.batch_sanity.max_samples,
            wandb_run=self.wandb_run,
            global_step=self.global_step,
            iteration=iteration,
        )

    def training_step(self, batch, batch_idx):
        batch_size = batch["c1"].shape[0]

        c1 = batch["c1"]
        c2 = batch["c2"]
        neg_idx = batch["neg_idx"]

        emb_c1, emb_c2 = self.discriminator.encode_multiple([c1, c2])
        pair_emb_c1, pair_emb_c2, labels, _, _ = _build_pairs(emb_c1, emb_c2, neg_idx)
        pred_p_paired = self.discriminator.discriminate(pair_emb_c1, pair_emb_c2)
        bce_loss = F.binary_cross_entropy(pred_p_paired, labels)

        self.log(
            "train/bce_loss",
            bce_loss,
            on_step=True,
            prog_bar=True,
            logger=True,
            batch_size=batch_size,
        )

        self._maybe_log_batch_sanity(batch=batch, split="train")

        return bce_loss

    def validation_step(self, batch, batch_idx):
        batch_size = batch["c1"].shape[0]

        c1 = batch["c1"]
        c2 = batch["c2"]
        neg_idx = batch["neg_idx"]

        emb_c1, emb_c2 = self.discriminator.encode_multiple([c1, c2])
        pair_emb_c1, pair_emb_c2, labels, _, _ = _build_pairs(emb_c1, emb_c2, neg_idx)
        pred_p_paired = self.discriminator.discriminate(pair_emb_c1, pair_emb_c2)
        bce_loss = F.binary_cross_entropy(pred_p_paired, labels)

        labels_int = labels.long()
        self.val_accuracy(pred_p_paired, labels_int)
        self.val_precision(pred_p_paired, labels_int)
        self.val_recall(pred_p_paired, labels_int)

        self.log(
            "val/bce_loss",
            bce_loss,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "val/accuracy",
            self.val_accuracy,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "val/precision",
            self.val_precision,
            batch_size=batch_size,
        )
        self.log(
            "val/recall",
            self.val_recall,
            batch_size=batch_size,
        )

        if not self.trainer.sanity_checking:
            self._maybe_log_batch_sanity(batch=batch, split="val")

        return bce_loss

    def on_validation_end(self):
        if self.trainer.sanity_checking:
            return

        # log only the selected simple metrics to the hydra log
        simple_metrics = ["train/bce_loss", "val/bce_loss"]
        metrics_line = " | ".join(
            [
                f"{k}: {self.trainer.callback_metrics[k].item():.4f}"
                for k in simple_metrics
                if k in self.trainer.callback_metrics
            ]
        )
        logger.info(f"val at step {self.global_step:06d} | {metrics_line}")

        # log a table with some pair vizualizations from a fixed batch
        fixed_val_batch = self._build_fixed_val_batch()
        fixed_batch = {
            "c1": fixed_val_batch["c1"].to(self.device),
            "c2": fixed_val_batch["c2"].to(self.device),
        }
        fixed_neg_idx = fixed_val_batch["neg_idx"].to(self.device)
        with torch.no_grad():
            emb_c1, emb_c2 = self.discriminator.encode_multiple(
                [fixed_batch["c1"], fixed_batch["c2"]]
            )
            pair_emb_c1, pair_emb_c2, labels, indices_1, indices_2 = _build_pairs(
                emb_c1, emb_c2, fixed_neg_idx
            )
            pred_p_paired = self.discriminator.discriminate(pair_emb_c1, pair_emb_c2)
        pred_label = (pred_p_paired >= 0.5).float()
        samplewise_info = {
            "indices_1": indices_1,
            "indices_2": indices_2,
            "metrics": {
                "label": labels,
                "pred_p_paired": pred_p_paired,
                "pred_label": pred_label,
                "is_correct": (pred_label == labels).float(),
            },
        }
        log_batch_viz(
            samplewise_info=samplewise_info,
            batch=fixed_batch,
            key="val/fixed_batch_viz",
            wandb_run=self.wandb_run,
            global_step=self.global_step,
        )

    def on_before_optimizer_step(self, optimizer):
        norms = discriminator_gradient_norms(self.discriminator)
        self.log_dict(
            {f"train/{k}": v for k, v in norms.items()},
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
        )

        if self.cfg.train.gradient_clipping.enabled:
            torch.nn.utils.clip_grad_norm_(
                self.discriminator.parameters(),
                max_norm=self.cfg.train.gradient_clipping.total_l2,
            )

    def configure_optimizers(self):
        if self.cfg.train.optimizer.type == "adam":
            return torch.optim.Adam(
                self.discriminator.parameters(),
                **self.cfg.train.optimizer.kwargs,
            )
        raise ValueError(f"Unsupported optimizer type: {self.cfg.train.optimizer.type}")
