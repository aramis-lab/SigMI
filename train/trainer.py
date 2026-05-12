import logging
from pathlib import Path

import lightning as L
import torch
import torch.nn.functional as F
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryPrecision,
    BinaryRecall,
)
from torchmetrics.functional.classification import (
    binary_accuracy,
    binary_auroc,
    binary_precision,
    binary_recall,
)

from train.log import (
    log_batch_viz,
)
from discriminator.model import Discriminator
from train.gradients import discriminator_gradient_norms
from utils.spacing import spacing_to_name

logger = logging.getLogger(__name__)


def _build_pairs(left, right, neg_indices):
    """
    first B samples are positive, stay as they are.
    next B*K samples are negatives from the precomputed group-local indices.
    """
    batch_size = left.shape[0]
    indices = torch.arange(batch_size, device=right.device)
    neg_indices = neg_indices.to(device=right.device, dtype=torch.long)
    assert neg_indices.ndim == 2, "neg_indices must have shape B x K"
    n_negatives_per_positive = neg_indices.shape[1]

    indices_1 = torch.cat(
        [indices, indices.repeat_interleave(n_negatives_per_positive)],
        dim=0,
    )
    indices_2 = torch.cat([indices, neg_indices.flatten()], dim=0)
    left = left[indices_1]
    right = right[indices_2]
    labels = torch.cat(
        [
            torch.ones((batch_size, 1), device=left.device, dtype=torch.float32),
            torch.zeros(
                (batch_size * n_negatives_per_positive, 1),
                device=left.device,
                dtype=torch.float32,
            ),
        ],
        dim=0,
    )
    return left, right, labels, indices_1, indices_2


def _compute_binary_metrics(pred_p_paired, labels, per_pair_bce_loss):
    """
    compute the small validation metric bundle from pairwise predictions.
    this mirrors the global torchmetrics values, with bce averaged per bucket.
    """
    target = labels.long()

    return {
        "bce_loss": per_pair_bce_loss.mean(),
        "accuracy": binary_accuracy(pred_p_paired, target),
        "precision": binary_precision(pred_p_paired, target),
        "recall": binary_recall(pred_p_paired, target),
        "auroc": binary_auroc(pred_p_paired, target),
    }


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
        self.val_auroc = BinaryAUROC()
        self.val_spacing_outputs = []

        assert cfg.train.train_loader_kwargs.batch_size > 1, "batch size must be > 1"

    @property
    def wandb_run(self):
        for trainer_logger in self.trainer.loggers:
            if trainer_logger.__class__.__name__ == "WandbLogger":
                return trainer_logger.experiment
        raise ValueError("Expected a WandbLogger in trainer.loggers")

    def _predict_shared_embedding_pairs(self, c1, c2, neg_indices):
        emb_c1, emb_c2 = self.discriminator.encode_multiple([c1, c2])
        left, right, labels, indices_1, indices_2 = _build_pairs(
            emb_c1,
            emb_c2,
            neg_indices,
        )
        pred_p_paired = self.discriminator.discriminate(left, right)
        return pred_p_paired, labels, indices_1, indices_2

    def _predict_paired_channel_pairs(self, c1, c2, neg_indices):
        left, right, labels, indices_1, indices_2 = _build_pairs(
            c1,
            c2,
            neg_indices,
        )
        pred_p_paired = self.discriminator.discriminate(left, right)
        return pred_p_paired, labels, indices_1, indices_2

    def _predict_pair_batch(self, c1, c2, neg_indices):
        if self.discriminator.architecture == "shared_embedding":
            return self._predict_shared_embedding_pairs(c1, c2, neg_indices)
        if self.discriminator.architecture == "paired_channel":
            return self._predict_paired_channel_pairs(c1, c2, neg_indices)
        raise ValueError(
            f"Unsupported discriminator architecture: {self.discriminator.architecture}"
        )

    def _maybe_log_batch_viz(
        self,
        batch,
        split,
        labels,
        pred_p_paired,
        indices_1,
        indices_2,
    ):
        if split == "train":
            self.train_batch_iteration += 1
            interval = self.cfg.train.batch_viz.train_interval
            iteration = self.train_batch_iteration
        else:
            self.val_batch_iteration += 1
            interval = self.cfg.train.batch_viz.val_interval
            iteration = self.val_batch_iteration

        if interval <= 0 or iteration % interval != 0:
            return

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
            batch=batch,
            key_prefix=f"{split}/batch_viz",
            wandb_run=self.wandb_run,
            global_step=self.global_step,
            iteration=iteration,
            max_samples=self.cfg.train.batch_viz.max_samples,
            local_dir=(
                Path(self.trainer.default_root_dir)
                / self.cfg.local_logging.batch_viz.dir
                if self.cfg.local_logging.batch_viz.enabled
                else None
            ),
        )

    def training_step(self, batch, batch_idx):
        batch_size = batch["c1"].shape[0]

        c1 = batch["c1"]
        c2 = batch["c2"]
        neg_indices = batch["neg_indices"]

        pred_p_paired, labels, indices_1, indices_2 = self._predict_pair_batch(
            c1,
            c2,
            neg_indices,
        )
        bce_loss = F.binary_cross_entropy(pred_p_paired, labels)

        self.log(
            "train/bce_loss",
            bce_loss,
            on_step=True,
            prog_bar=True,
            logger=True,
            batch_size=batch_size,
        )

        self._maybe_log_batch_viz(
            batch=batch,
            split="train",
            labels=labels,
            pred_p_paired=pred_p_paired,
            indices_1=indices_1,
            indices_2=indices_2,
        )

        return bce_loss

    def validation_step(self, batch, batch_idx):
        batch_size = batch["c1"].shape[0]

        c1 = batch["c1"]
        c2 = batch["c2"]
        neg_indices = batch["neg_indices"]

        pred_p_paired, labels, indices_1, indices_2 = self._predict_pair_batch(
            c1,
            c2,
            neg_indices,
        )
        per_pair_bce_loss = F.binary_cross_entropy(
            pred_p_paired,
            labels,
            reduction="none",
        )
        bce_loss = per_pair_bce_loss.mean()

        labels_int = labels.long()
        self.val_accuracy(pred_p_paired, labels_int)
        self.val_precision(pred_p_paired, labels_int)
        self.val_recall(pred_p_paired, labels_int)
        self.val_auroc(pred_p_paired, labels_int)
        self.val_spacing_outputs.append(
            {
                "pred_p_paired": pred_p_paired.detach().cpu(),
                "labels": labels.detach().cpu(),
                "per_pair_bce_loss": per_pair_bce_loss.detach().cpu(),
                "spacing": batch["spacing"][indices_1].detach().cpu(),
            }
        )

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
        self.log(
            "val/auroc",
            self.val_auroc,
            batch_size=batch_size,
        )

        if not self.trainer.sanity_checking:
            self._maybe_log_batch_viz(
                batch=batch,
                split="val",
                labels=labels,
                pred_p_paired=pred_p_paired,
                indices_1=indices_1,
                indices_2=indices_2,
            )

        return bce_loss

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            self.val_spacing_outputs.clear()
            return

        if len(self.val_spacing_outputs) == 0:
            return

        pred_p_paired = torch.cat(
            [output["pred_p_paired"] for output in self.val_spacing_outputs],
            dim=0,
        )
        labels = torch.cat(
            [output["labels"] for output in self.val_spacing_outputs],
            dim=0,
        )
        per_pair_bce_loss = torch.cat(
            [output["per_pair_bce_loss"] for output in self.val_spacing_outputs],
            dim=0,
        )
        spacing = torch.cat(
            [output["spacing"] for output in self.val_spacing_outputs],
            dim=0,
        )

        spacing_metric_log = {}
        unique_spacings = torch.unique(spacing, dim=0)
        for spacing_value in unique_spacings:
            spacing_mask = (spacing == spacing_value).all(dim=1)
            spacing_pred_p_paired = pred_p_paired[spacing_mask]
            spacing_labels = labels[spacing_mask]
            metrics = _compute_binary_metrics(
                spacing_pred_p_paired,
                spacing_labels,
                per_pair_bce_loss[spacing_mask],
            )
            spacing_key = spacing_to_name(spacing_value)
            for metric_name, metric_value in metrics.items():
                spacing_metric_log[f"val/by_spacing/{spacing_key}/{metric_name}"] = (
                    metric_value
                )
            spacing_metric_log[f"val/by_spacing/{spacing_key}/n_pairs"] = (
                spacing_mask.sum()
            )

        self.log_dict(
            spacing_metric_log,
            prog_bar=False,
            logger=True,
            sync_dist=True,
        )
        self.val_spacing_outputs.clear()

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
