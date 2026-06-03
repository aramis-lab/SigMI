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


def _compute_binary_metrics(pred_p_paired, labels):
    """
    compute the small validation metric bundle from pairwise predictions.
    this mirrors the global torchmetrics values.
    """
    target = labels.long()

    return {
        "accuracy": binary_accuracy(pred_p_paired, target),
        "precision": binary_precision(pred_p_paired, target),
        "recall": binary_recall(pred_p_paired, target),
        "auroc": binary_auroc(pred_p_paired, target),
    }


def _symmetric_group_infonce_loss(emb_c1, emb_c2, group_idx, temperature):
    assert temperature > 0.0, "InfoNCE temperature must be > 0"
    assert emb_c1.shape == emb_c2.shape, "paired embeddings must have the same shape"
    assert emb_c1.ndim == 2, "InfoNCE expects B x D embeddings"

    group_idx = group_idx.to(device=emb_c1.device)
    emb_c1 = F.normalize(emb_c1, dim=-1)
    emb_c2 = F.normalize(emb_c2, dim=-1)

    loss_sum = emb_c1.new_tensor(0.0)
    n_queries = 0
    for group_value in torch.unique(group_idx):
        group_mask = group_idx == group_value
        group_size = int(group_mask.sum().item())
        assert group_size > 1, "InfoNCE requires at least two samples per group"

        logits = emb_c1[group_mask] @ emb_c2[group_mask].T
        logits = logits / temperature
        targets = torch.arange(group_size, device=emb_c1.device)
        loss_sum = loss_sum + F.cross_entropy(logits, targets, reduction="sum")
        loss_sum = loss_sum + F.cross_entropy(logits.T, targets, reduction="sum")
        n_queries += 2 * group_size

    return loss_sum / n_queries


def _bce_with_logits_loss(logits, labels, batch_size, normalization):
    per_pair_loss = F.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
    )
    if normalization == "pair_count":
        return per_pair_loss.mean(), per_pair_loss
    if normalization == "batch_size":
        return per_pair_loss.sum() / batch_size, per_pair_loss
    raise ValueError(
        "discriminator_ce.normalization must be pair_count or batch_size, "
        f"got {normalization}"
    )


def sobel_gradient_magnitude(x):
    """compute a per-channel 3d sobel gradient magnitude volume.
    the returned tensor has the same shape as the input
    """
    assert x.ndim == 5, "sobel_gradient_magnitude expects B x C x Z x Y x X"
    batch_size, n_channels, z_size, y_size, x_size = x.shape
    device = x.device
    dtype = x.dtype

    h = torch.tensor([1, 2, 1], dtype=dtype, device=device)
    h_tick = torch.tensor([-1, 0, 1], dtype=dtype, device=device)
    gz_kernel = h_tick.view(3, 1, 1) * h.view(1, 3, 1) * h.view(1, 1, 3)
    gy_kernel = h.view(3, 1, 1) * h_tick.view(1, 3, 1) * h.view(1, 1, 3)
    gx_kernel = h.view(3, 1, 1) * h.view(1, 3, 1) * h_tick.view(1, 1, 3)
    sobel_kernel = torch.stack([gz_kernel, gy_kernel, gx_kernel], dim=0).unsqueeze(1)
    sobel_kernel = sobel_kernel / sobel_kernel.abs().sum(dim=(1, 2, 3, 4), keepdim=True)

    x_reshaped = x.reshape(batch_size * n_channels, 1, z_size, y_size, x_size)
    gradient = F.conv3d(x_reshaped, sobel_kernel, padding=1)
    magnitude = torch.linalg.vector_norm(gradient, dim=1)
    return magnitude.reshape(batch_size, n_channels, z_size, y_size, x_size)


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

        is_embedding_discriminator = hasattr(discriminator, "encode_multiple")

        assert (
            cfg.train.trainer_kwargs.accumulate_grad_batches >= 1
        ), "accumulate_grad_batches must be >= 1"
        assert (
            cfg.train.effective_train_batch_size
            % cfg.train.trainer_kwargs.accumulate_grad_batches
            == 0
        ), "effective_train_batch_size must be divisible by accumulate_grad_batches"
        assert (
            cfg.train.micro_batch_size
            == cfg.train.effective_train_batch_size
            // cfg.train.trainer_kwargs.accumulate_grad_batches
        ), "micro_batch_size must match effective_train_batch_size // accumulate_grad_batches"
        assert cfg.train.micro_batch_size > 1, "micro_batch_size must be > 1"
        assert (
            cfg.train.batch_viz.max_samples <= cfg.train.micro_batch_size
        ), "batch_viz.max_samples must be <= train micro batch size"
        assert (
            cfg.train.loss.reconstruction.weight == 0.0
            or discriminator.architecture == "mlp_head"
        ), "reconstruction loss is only supported for mlp_head"
        assert cfg.train.loss.reconstruction.loss_type in [
            "l1",
            "l2",
        ], "reconstruction loss_type must be l1 or l2"
        assert cfg.train.loss.reconstruction.target in [
            "raw_input",
            "sobel_gradient_magnitude",
        ], "reconstruction target must be raw_input or sobel_gradient_magnitude"
        assert (
            cfg.train.loss.infonce.temperature > 0.0
        ), "InfoNCE temperature must be > 0"
        assert (
            cfg.train.loss.infonce.weight == 0.0 or is_embedding_discriminator
        ), "InfoNCE loss is only supported for embedding discriminators"
        assert cfg.train.loss.discriminator_ce.normalization in [
            "pair_count",
            "batch_size",
        ], "discriminator_ce.normalization must be pair_count or batch_size"
        if discriminator.architecture == "clip":
            assert (
                cfg.train.loss.discriminator_ce.weight == 0.0
            ), "clip uses pure InfoNCE; set discriminator_ce.weight=0.0"
            assert (
                cfg.train.loss.infonce.weight > 0.0
            ), "clip requires infonce.weight > 0.0"
            assert (
                cfg.train.loss.reconstruction.weight == 0.0
            ), "clip uses pure InfoNCE; set reconstruction.weight=0.0"
        assert (
            cfg.train.loss.discriminator_ce.weight > 0.0
            or cfg.train.loss.infonce.weight > 0.0
            or cfg.train.loss.reconstruction.weight > 0.0
        ), "at least one loss component must have positive weight"

    @property
    def wandb_run(self):
        if not self.cfg.wandb.enabled:
            return None
        for trainer_logger in self.trainer.loggers:
            if trainer_logger.__class__.__name__ == "WandbLogger":
                return trainer_logger.experiment
        raise ValueError("Expected a WandbLogger in trainer.loggers")

    def _predict_embedding_pairs(self, c1, c2, neg_indices):
        emb_c1, emb_c2 = self.discriminator.encode_multiple([c1, c2])
        left, right, labels, indices_1, indices_2 = _build_pairs(
            emb_c1,
            emb_c2,
            neg_indices,
        )
        logits = self.discriminator.discriminate_logits(left, right)
        pred_p_paired = self.discriminator.logits_to_probabilities(logits)
        if self.discriminator.decoder_enabled:
            reconstruction = {
                "c1": self.discriminator.reconstruct(emb_c1),
                "c2": self.discriminator.reconstruct(emb_c2),
            }
        else:
            reconstruction = None
        return (
            pred_p_paired,
            labels,
            indices_1,
            indices_2,
            reconstruction,
            emb_c1,
            emb_c2,
            logits,
        )

    def _predict_paired_channel_pairs(self, c1, c2, neg_indices):
        left, right, labels, indices_1, indices_2 = _build_pairs(
            c1,
            c2,
            neg_indices,
        )
        logits = self.discriminator.discriminate_logits(left, right)
        pred_p_paired = self.discriminator.logits_to_probabilities(logits)
        return pred_p_paired, labels, indices_1, indices_2, None, None, None, logits

    def _predict_pair_batch(self, c1, c2, neg_indices):
        if self.discriminator.architecture in [
            "mlp_head",
            "clip",
            "siglip",
        ]:
            return self._predict_embedding_pairs(c1, c2, neg_indices)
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
        reconstruction,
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
        if reconstruction is not None:
            samplewise_info["reconstructions"] = reconstruction
            samplewise_info["reconstruction_targets"] = {
                "c1": self._reconstruction_target(batch["c1"]),
                "c2": self._reconstruction_target(batch["c2"]),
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

    def _reconstruction_target(self, x):
        reconstruction_target = self.cfg.train.loss.reconstruction.target
        if reconstruction_target == "raw_input":
            return x
        if reconstruction_target == "sobel_gradient_magnitude":
            return sobel_gradient_magnitude(x)
        raise ValueError(
            "reconstruction target must be raw_input or sobel_gradient_magnitude"
        )

    def _single_reconstruction_loss(self, prediction, target):
        assert (
            prediction.shape == target.shape
        ), "reconstruction prediction and target shapes must match"
        if self.cfg.train.loss.reconstruction.loss_type == "l1":
            return F.l1_loss(prediction, target)
        if self.cfg.train.loss.reconstruction.loss_type == "l2":
            return F.mse_loss(prediction, target)
        raise ValueError("reconstruction loss_type must be l1 or l2")

    def _compute_reconstruction_loss(self, c1, c2, reconstruction):
        c1_loss = self._single_reconstruction_loss(
            reconstruction["c1"],
            self._reconstruction_target(c1),
        )
        c2_loss = self._single_reconstruction_loss(
            reconstruction["c2"],
            self._reconstruction_target(c2),
        )
        return 0.5 * (c1_loss + c2_loss)

    def _compute_infonce_loss(self, emb_c1, emb_c2, group_idx):
        if self.cfg.train.loss.infonce.weight == 0.0:
            return None
        assert (
            emb_c1 is not None and emb_c2 is not None
        ), "InfoNCE loss requires embeddings"
        return _symmetric_group_infonce_loss(
            emb_c1=emb_c1,
            emb_c2=emb_c2,
            group_idx=group_idx,
            temperature=self.cfg.train.loss.infonce.temperature,
        )

    def _compute_loss(
        self,
        logits,
        labels,
        batch_size,
        c1,
        c2,
        reconstruction,
        emb_c1,
        emb_c2,
        group_idx,
    ):
        assert any(
            loss_weight > 0.0
            for loss_weight in [
                self.cfg.train.loss.discriminator_ce.weight,
                self.cfg.train.loss.reconstruction.weight,
                self.cfg.train.loss.infonce.weight,
            ]
        ), "at least one loss component must be enabled"

        loss = 0.0
        discriminator_loss = None
        per_pair_bce_loss = None
        if self.cfg.train.loss.discriminator_ce.weight > 0.0:
            discriminator_loss, per_pair_bce_loss = _bce_with_logits_loss(
                logits=logits,
                labels=labels,
                batch_size=batch_size,
                normalization=self.cfg.train.loss.discriminator_ce.normalization,
            )
            loss = loss + self.cfg.train.loss.discriminator_ce.weight * discriminator_loss

        reconstruction_loss = None
        if self.cfg.train.loss.reconstruction.weight > 0.0:
            assert reconstruction is not None, "reconstruction loss requires decoder output"
            reconstruction_loss = self._compute_reconstruction_loss(
                c1,
                c2,
                reconstruction,
            )
            loss = loss + (
                self.cfg.train.loss.reconstruction.weight * reconstruction_loss
            )

        infonce_loss = None
        if self.cfg.train.loss.infonce.weight > 0.0:
            infonce_loss = self._compute_infonce_loss(emb_c1, emb_c2, group_idx)
            loss = loss + self.cfg.train.loss.infonce.weight * infonce_loss

        return {
            "loss": loss,
            "discriminator_loss": discriminator_loss,
            "per_pair_bce_loss": per_pair_bce_loss,
            "reconstruction_loss": reconstruction_loss,
            "infonce_loss": infonce_loss,
        }

    def training_step(self, batch, batch_idx):
        batch_size = batch["c1"].shape[0]

        c1 = batch["c1"]
        c2 = batch["c2"]
        neg_indices = batch["neg_indices"]

        (
            pred_p_paired,
            labels,
            indices_1,
            indices_2,
            reconstruction,
            emb_c1,
            emb_c2,
            logits,
        ) = self._predict_pair_batch(
            c1,
            c2,
            neg_indices,
        )
        losses = self._compute_loss(
            logits=logits,
            labels=labels,
            batch_size=batch_size,
            c1=c1,
            c2=c2,
            reconstruction=reconstruction,
            emb_c1=emb_c1,
            emb_c2=emb_c2,
            group_idx=batch["group_idx"],
        )
        loss = losses["loss"]
        discriminator_loss = losses["discriminator_loss"]
        reconstruction_loss = losses["reconstruction_loss"]
        infonce_loss = losses["infonce_loss"]

        if discriminator_loss is not None:
            self.log(
                "train/bce_loss",
                discriminator_loss,
                on_step=True,
                prog_bar=True,
                logger=True,
                batch_size=batch_size,
            )
        if reconstruction_loss is not None:
            self.log(
                "train/reconstruction_loss",
                reconstruction_loss,
                on_step=True,
                prog_bar=True,
                logger=True,
                batch_size=batch_size,
            )
        if infonce_loss is not None:
            self.log(
                "train/infonce_loss",
                infonce_loss,
                on_step=True,
                prog_bar=True,
                logger=True,
                batch_size=batch_size,
            )
        self.log(
            "train/loss",
            loss,
            on_step=True,
            prog_bar=False,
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
            reconstruction=reconstruction,
        )

        return loss

    def validation_step(self, batch, batch_idx):
        batch_size = batch["c1"].shape[0]

        c1 = batch["c1"]
        c2 = batch["c2"]
        neg_indices = batch["neg_indices"]

        (
            pred_p_paired,
            labels,
            indices_1,
            indices_2,
            reconstruction,
            emb_c1,
            emb_c2,
            logits,
        ) = self._predict_pair_batch(
            c1,
            c2,
            neg_indices,
        )
        losses = self._compute_loss(
            logits=logits,
            labels=labels,
            batch_size=batch_size,
            c1=c1,
            c2=c2,
            reconstruction=reconstruction,
            emb_c1=emb_c1,
            emb_c2=emb_c2,
            group_idx=batch["group_idx"],
        )
        loss = losses["loss"]
        discriminator_loss = losses["discriminator_loss"]
        per_pair_bce_loss = losses["per_pair_bce_loss"]
        reconstruction_loss = losses["reconstruction_loss"]
        infonce_loss = losses["infonce_loss"]

        labels_int = labels.long()
        self.val_accuracy(pred_p_paired, labels_int)
        self.val_precision(pred_p_paired, labels_int)
        self.val_recall(pred_p_paired, labels_int)
        self.val_auroc(pred_p_paired, labels_int)
        self.val_spacing_outputs.append(
            {
                "pred_p_paired": pred_p_paired.detach().cpu(),
                "labels": labels.detach().cpu(),
                "per_pair_bce_loss": (
                    per_pair_bce_loss.detach().cpu()
                    if per_pair_bce_loss is not None
                    else None
                ),
                "spacing": batch["spacing"][indices_1].detach().cpu(),
            }
        )

        if discriminator_loss is not None:
            self.log(
                "val/bce_loss",
                discriminator_loss,
                prog_bar=True,
                batch_size=batch_size,
            )
        if reconstruction_loss is not None:
            self.log(
                "val/reconstruction_loss",
                reconstruction_loss,
                prog_bar=True,
                batch_size=batch_size,
            )
        if infonce_loss is not None:
            self.log(
                "val/infonce_loss",
                infonce_loss,
                prog_bar=True,
                batch_size=batch_size,
            )
        self.log(
            "val/loss",
            loss,
            prog_bar=False,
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
                reconstruction=reconstruction,
            )

        return loss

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
        per_pair_bce_loss_chunks = [
            output["per_pair_bce_loss"] for output in self.val_spacing_outputs
        ]
        per_pair_bce_loss = (
            None
            if any(chunk is None for chunk in per_pair_bce_loss_chunks)
            else torch.cat(per_pair_bce_loss_chunks, dim=0)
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
            )
            spacing_key = spacing_to_name(spacing_value)
            for metric_name, metric_value in metrics.items():
                spacing_metric_log[f"val/by_spacing/{spacing_key}/{metric_name}"] = (
                    metric_value
                )
            if per_pair_bce_loss is not None:
                spacing_metric_log[f"val/by_spacing/{spacing_key}/bce_loss"] = (
                    per_pair_bce_loss[spacing_mask].mean()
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
        simple_metrics = [
            "train/bce_loss",
            "train/infonce_loss",
            "val/bce_loss",
            "val/infonce_loss",
        ]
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
