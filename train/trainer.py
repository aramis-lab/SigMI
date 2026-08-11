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
from eval.registration.controlled_deformation_dataset import (
    build_native_positive_patch_dataset,
)
from eval.registration.controlled_deformation_evaluator import (
    evaluate_controlled_deformations,
)
from eval.registration.evaluator import run_registration_eval
from utils.spacing import spacing_to_name

logger = logging.getLogger(__name__)


def _build_optimizer(optimizer_cfg, parameters):
    """build the configured optimizer for discriminator parameters."""
    if optimizer_cfg.type == "adam":
        return torch.optim.Adam(parameters, **optimizer_cfg.kwargs)
    if optimizer_cfg.type == "adamw":
        return torch.optim.AdamW(parameters, **optimizer_cfg.kwargs)
    raise ValueError(f"Unsupported optimizer type: {optimizer_cfg.type}")


def _build_lr_scheduler(lr_scheduler_cfg, optimizer):
    """build the optional learning-rate schedule around an optimizer."""
    if lr_scheduler_cfg.type == "none":
        return None
    if lr_scheduler_cfg.type == "cosine_annealing":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            **lr_scheduler_cfg.kwargs,
        )
    raise ValueError(f"Unsupported lr scheduler type: {lr_scheduler_cfg.type}")


def _build_pairs(left, right, neg_indices, is_positive_pair):
    """
    direct pairs keep their explicit labels.
    group-constructed negatives are added only for the original positive pairs.
    """
    batch_size = left.shape[0]
    indices = torch.arange(batch_size, device=right.device)
    neg_indices = neg_indices.to(device=right.device, dtype=torch.long)
    is_positive_pair = is_positive_pair.to(
        device=right.device,
        dtype=torch.bool,
    )
    assert neg_indices.ndim == 2, "neg_indices must have shape B x K"
    assert is_positive_pair.shape == (batch_size,), (
        "is_positive_pair must have shape B"
    )
    positive_indices = indices[is_positive_pair]
    n_negatives_per_positive = neg_indices.shape[1]

    indices_1 = torch.cat(
        [
            indices,
            positive_indices.repeat_interleave(n_negatives_per_positive),
        ],
        dim=0,
    )
    indices_2 = torch.cat(
        [
            indices,
            neg_indices[is_positive_pair].flatten(),
        ],
        dim=0,
    )
    left = left[indices_1]
    right = right[indices_2]
    labels = torch.cat(
        [
            is_positive_pair.to(dtype=torch.float32).unsqueeze(1),
            torch.zeros(
                (positive_indices.shape[0] * n_negatives_per_positive, 1),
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


def _scale_variable_microbatch_loss(loss, batch_size, nominal_batch_size):
    """
    weight accumulated gradients by the number of samples actually present.
    full microbatches retain the previous loss scale.
    """
    assert 1 <= batch_size <= nominal_batch_size, (
        f"actual microbatch size {batch_size} must be within "
        f"[1, {nominal_batch_size}]"
    )
    return loss * (batch_size / nominal_batch_size)


class DiscriminatorTrainer(L.LightningModule):
    def __init__(self, cfg, discriminator: Discriminator):
        super().__init__()
        self.cfg = cfg
        self.discriminator = discriminator
        self.train_batch_iteration = 0
        self.val_batch_iteration = 0
        self.completed_validation_epochs = 0
        self.latest_registration_tre_mean_mm = float("nan")
        self.controlled_deformation_dataset = None
        self.latest_controlled_deformation_metrics = {
            f"{deformation_type}_{metric_name}": float("nan")
            for deformation_type in (
                "translation",
                "rotation",
                "nonlinear",
                "nonlinear_single",
            )
            for metric_name in (
                "directed_linearity",
                "fraction_monotonically_increasing",
                "monotonic_step_fraction",
                "endpoint_score_delta",
            )
        }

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
        assert cfg.train.batch_viz.train_batches >= 0, (
            "batch_viz.train_batches must be non-negative"
        )
        assert cfg.train.batch_viz.val_batches >= 0, (
            "batch_viz.val_batches must be non-negative"
        )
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
            cfg.train.loss.discriminator_ce.weight > 0.0
            or cfg.train.loss.infonce.weight > 0.0
        ), "at least one loss component must have positive weight"

    @property
    def wandb_run(self):
        if not self.cfg.wandb.enabled:
            return None
        for trainer_logger in self.trainer.loggers:
            if trainer_logger.__class__.__name__ == "WandbLogger":
                return trainer_logger.experiment
        raise ValueError("Expected a WandbLogger in trainer.loggers")

    def _predict_embedding_pairs(
        self,
        c1,
        c2,
        neg_indices,
        is_positive_pair,
    ):
        emb_c1, emb_c2 = self.discriminator.encode_multiple([c1, c2])
        left, right, labels, indices_1, indices_2 = _build_pairs(
            emb_c1,
            emb_c2,
            neg_indices,
            is_positive_pair,
        )
        logits = self.discriminator.discriminate_logits(left, right)
        pred_p_paired = self.discriminator.logits_to_probabilities(logits)
        return (
            pred_p_paired,
            labels,
            indices_1,
            indices_2,
            emb_c1,
            emb_c2,
            logits,
        )

    def _predict_paired_channel_pairs(
        self,
        c1,
        c2,
        neg_indices,
        is_positive_pair,
    ):
        left, right, labels, indices_1, indices_2 = _build_pairs(
            c1,
            c2,
            neg_indices,
            is_positive_pair,
        )
        logits = self.discriminator.discriminate_logits(left, right)
        pred_p_paired = self.discriminator.logits_to_probabilities(logits)
        return pred_p_paired, labels, indices_1, indices_2, None, None, logits

    def _predict_pair_batch(
        self,
        c1,
        c2,
        neg_indices,
        is_positive_pair,
    ):
        if self.discriminator.architecture in [
            "mlp_head",
            "clip",
            "siglip",
        ]:
            return self._predict_embedding_pairs(
                c1,
                c2,
                neg_indices,
                is_positive_pair,
            )
        if self.discriminator.architecture == "paired_channel":
            return self._predict_paired_channel_pairs(
                c1,
                c2,
                neg_indices,
                is_positive_pair,
            )
        raise ValueError(
            f"Unsupported discriminator architecture: {self.discriminator.architecture}"
        )

    def _log_deformation_stats(self, batch, batch_size):
        if "deform_sigma" not in batch:
            return

        n_deformed_negative_copies = (
            self.cfg.train.data_pipeline.deformed_negative_pairs.n_copies_per_positive
        )
        deformation_mask = (
            ~batch["is_positive_pair"]
            if n_deformed_negative_copies > 0
            else torch.ones_like(batch["is_positive_pair"], dtype=torch.bool)
        )
        metrics = {
            "train/deform_sigma": (
                batch["deform_sigma"][deformation_mask].float().mean()
            ),
        }
        if n_deformed_negative_copies == 0:
            deform_failed = batch["deform_failed"][deformation_mask].float()
            metrics.update(
                {
                    "train/deform_n_attempts": (
                        batch["deform_n_attempts"][deformation_mask]
                        .float()
                        .mean()
                    ),
                    "train/deform_failure_rate": deform_failed.mean(),
                    "train/deform_overlap": (
                        batch["deform_overlap"][deformation_mask]
                        .float()
                        .mean()
                    ),
                    "train/deform_mean_tried_overlap": (
                        batch["deform_mean_tried_overlap"][deformation_mask]
                        .float()
                        .mean()
                    ),
                }
            )
        self.log_dict(
            metrics,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )

    def _batch_viz_due(self, split):
        if split == "train":
            self.train_batch_iteration += 1
            iteration = self.train_batch_iteration
            count = self.cfg.train.batch_viz.train_batches
        else:
            self.val_batch_iteration += 1
            iteration = self.val_batch_iteration
            count = self.cfg.train.batch_viz.val_batches
        return iteration <= count, iteration

    def _maybe_log_batch_viz(
        self,
        batch,
        split,
        labels,
        pred_p_paired,
        indices_1,
        indices_2,
    ):
        due, iteration = self._batch_viz_due(split)
        if not due:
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

    def _compute_infonce_loss(
        self,
        emb_c1,
        emb_c2,
        group_idx,
        is_positive_pair,
    ):
        if self.cfg.train.loss.infonce.weight == 0.0:
            return None
        assert (
            emb_c1 is not None and emb_c2 is not None
        ), "InfoNCE loss requires embeddings"
        return _symmetric_group_infonce_loss(
            emb_c1=emb_c1[is_positive_pair],
            emb_c2=emb_c2[is_positive_pair],
            group_idx=group_idx[is_positive_pair],
            temperature=self.cfg.train.loss.infonce.temperature,
        )

    def _compute_loss(
        self,
        logits,
        labels,
        batch_size,
        emb_c1,
        emb_c2,
        group_idx,
        is_positive_pair,
    ):
        assert any(
            loss_weight > 0.0
            for loss_weight in [
                self.cfg.train.loss.discriminator_ce.weight,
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

        infonce_loss = None
        if self.cfg.train.loss.infonce.weight > 0.0:
            infonce_loss = self._compute_infonce_loss(
                emb_c1,
                emb_c2,
                group_idx,
                is_positive_pair,
            )
            loss = loss + self.cfg.train.loss.infonce.weight * infonce_loss

        return {
            "loss": loss,
            "discriminator_loss": discriminator_loss,
            "per_pair_bce_loss": per_pair_bce_loss,
            "infonce_loss": infonce_loss,
        }

    def training_step(self, batch, batch_idx):
        is_positive_pair = batch["is_positive_pair"].bool()
        batch_size = int(is_positive_pair.sum().item())

        c1 = batch["c1"]
        c2 = batch["c2"]
        neg_indices = batch["neg_indices"]

        (
            pred_p_paired,
            labels,
            indices_1,
            indices_2,
            emb_c1,
            emb_c2,
            logits,
        ) = self._predict_pair_batch(
            c1,
            c2,
            neg_indices,
            is_positive_pair,
        )
        losses = self._compute_loss(
            logits=logits,
            labels=labels,
            batch_size=batch_size,
            emb_c1=emb_c1,
            emb_c2=emb_c2,
            group_idx=batch["group_idx"],
            is_positive_pair=is_positive_pair,
        )
        loss = losses["loss"]
        discriminator_loss = losses["discriminator_loss"]
        per_pair_bce_loss = losses["per_pair_bce_loss"]
        infonce_loss = losses["infonce_loss"]
        optimization_loss = _scale_variable_microbatch_loss(
            loss=loss,
            batch_size=batch_size,
            nominal_batch_size=self.cfg.train.micro_batch_size,
        )

        if discriminator_loss is not None:
            self.log(
                "train/bce_loss",
                discriminator_loss,
                on_step=True,
                prog_bar=True,
                logger=True,
                batch_size=batch_size,
            )
            self.log(
                "train/bce_loss_per_pair",
                per_pair_bce_loss.mean(),
                on_step=True,
                prog_bar=False,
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
        self.log(
            "train/optimization_loss",
            optimization_loss,
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            "train/micro_batch_size",
            float(batch_size),
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        source_volume_count = batch["source_volume_count"]
        assert torch.all(source_volume_count == source_volume_count[0]), (
            "source_volume_count must match across the patch group"
        )
        self.log(
            "train/source_volume_count",
            source_volume_count[0].float(),
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        self._log_deformation_stats(batch=batch, batch_size=batch_size)

        self._maybe_log_batch_viz(
            batch=batch,
            split="train",
            labels=labels,
            pred_p_paired=pred_p_paired,
            indices_1=indices_1,
            indices_2=indices_2,
        )

        return optimization_loss

    def validation_step(self, batch, batch_idx):
        c1 = batch["c1"]
        c2 = batch["c2"]
        batch_size = c1.shape[0]
        is_positive_pair = torch.ones(
            batch_size,
            device=c1.device,
            dtype=torch.bool,
        )
        neg_indices = batch["neg_indices"]

        (
            pred_p_paired,
            labels,
            indices_1,
            indices_2,
            emb_c1,
            emb_c2,
            logits,
        ) = self._predict_pair_batch(
            c1,
            c2,
            neg_indices,
            is_positive_pair,
        )
        losses = self._compute_loss(
            logits=logits,
            labels=labels,
            batch_size=batch_size,
            emb_c1=emb_c1,
            emb_c2=emb_c2,
            group_idx=batch["group_idx"],
            is_positive_pair=is_positive_pair,
        )
        loss = losses["loss"]
        discriminator_loss = losses["discriminator_loss"]
        per_pair_bce_loss = losses["per_pair_bce_loss"]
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
                prog_bar=False,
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
            prog_bar=True,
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
        self._maybe_run_extensive_validation()

    def _maybe_run_extensive_validation(self):
        if self.trainer.sanity_checking:
            return
        self.completed_validation_epochs += 1
        extensive_cfg = self.cfg.train.extensive_validation
        cadence_reached = (
            self.global_step >= extensive_cfg.start_step
            and (self.global_step - extensive_cfg.start_step)
            % extensive_cfg.every_n_train_steps
            == 0
        )
        registration_cfg = extensive_cfg.registration
        controlled_cfg = extensive_cfg.controlled_deformation
        registration_should_run = cadence_reached and registration_cfg.enabled
        controlled_should_run = cadence_reached and controlled_cfg.enabled
        if registration_should_run or controlled_should_run:
            artifact_dir = (
                Path(self.trainer.default_root_dir)
                / extensive_cfg.artifact_dir
                / (
                    f"validation_epoch_{self.completed_validation_epochs:04d}_"
                    f"step_{self.global_step:06d}"
                )
            )
        if registration_should_run:
            registration_results = run_registration_eval(
                registration_cfg=registration_cfg,
                data_cfg=registration_cfg.data,
                seed=self.cfg.seed,
                device=self.device,
                model=self.discriminator,
                output_dir=artifact_dir / registration_cfg.artifact_dir,
            )
            self.latest_registration_tre_mean_mm = registration_results[
                "tre_mean_mm"
            ]

        if controlled_should_run:
            if self.controlled_deformation_dataset is None:
                self.controlled_deformation_dataset = (
                    build_native_positive_patch_dataset(
                        data_cfg=controlled_cfg.data,
                        selection_cfg=controlled_cfg.dataset,
                        seed=self.cfg.seed,
                    )
                )
            with torch.inference_mode():
                controlled_results = evaluate_controlled_deformations(
                    dataset=self.controlled_deformation_dataset,
                    controlled_cfg=controlled_cfg,
                    seed=self.cfg.seed,
                    device=self.device,
                    model=self.discriminator,
                    output_dir=artifact_dir / controlled_cfg.artifact_dir,
                )
            for deformation_type, deformation_results in controlled_results[
                "deformations"
            ].items():
                self.latest_controlled_deformation_metrics[
                    f"{deformation_type}_directed_linearity"
                ] = deformation_results["mean_directed_linearity"]
                self.latest_controlled_deformation_metrics[
                    f"{deformation_type}_fraction_monotonically_increasing"
                ] = deformation_results["fraction_monotonically_increasing"]
                self.latest_controlled_deformation_metrics[
                    f"{deformation_type}_monotonic_step_fraction"
                ] = deformation_results["mean_monotonic_step_fraction"]
                self.latest_controlled_deformation_metrics[
                    f"{deformation_type}_endpoint_score_delta"
                ] = deformation_results["mean_endpoint_score_delta"]

        self.log(
            "val/registration_evaluated",
            float(registration_should_run),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )
        self.log(
            "val/controlled_deformation_evaluated",
            float(controlled_should_run),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )
        self.log(
            "val/registration_tre_mean_mm",
            self.latest_registration_tre_mean_mm,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )
        for (
            metric_name,
            metric_value,
        ) in self.latest_controlled_deformation_metrics.items():
            self.log(
                f"val/controlled_deformation_{metric_name}",
                metric_value,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
            )
        if registration_should_run or controlled_should_run:
            checkpoint_name = extensive_cfg.checkpoint_filename.format(
                step=self.global_step
            )
            checkpoint_path = (
                Path(self.trainer.default_root_dir)
                / extensive_cfg.checkpoint_dir
                / checkpoint_name
            )
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            self.trainer.save_checkpoint(checkpoint_path)

    def on_validation_end(self):
        if self.trainer.sanity_checking:
            return

        # log only the selected simple metrics to the hydra log
        simple_metrics = [
            "train/bce_loss",
            "train/infonce_loss",
            "val/infonce_loss",
            "val/auroc",
            "val/registration_tre_mean_mm",
        ]
        metrics_line = " | ".join(
            [
                f"{k}: {self.trainer.callback_metrics[k].item():.4f}"
                for k in simple_metrics
                if k in self.trainer.callback_metrics
                and torch.isfinite(self.trainer.callback_metrics[k]).item()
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
        optimizer = _build_optimizer(
            optimizer_cfg=self.cfg.train.optimizer,
            parameters=self.discriminator.parameters(),
        )
        lr_scheduler = _build_lr_scheduler(
            lr_scheduler_cfg=self.cfg.train.lr_scheduler,
            optimizer=optimizer,
        )
        if lr_scheduler is None:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": self.cfg.train.lr_scheduler.interval,
                "frequency": self.cfg.train.lr_scheduler.frequency,
            },
        }
