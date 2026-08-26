import logging
import math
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
from discriminator.fully_convolutional import FullyConvolutional3DSigLIP, p_joint
from train.gradients import discriminator_gradient_norms
from eval.registration.controlled_deformation_dataset import (
    build_native_positive_patch_dataset,
)
from eval.registration.controlled_deformation_evaluator import (
    evaluate_controlled_deformations,
)
from eval.registration.evaluator import run_registration_eval
from train.multi_dataset import accumulation_batches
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


def _mixup_target_matrix(alpha, partner_indices):
    """build the B by B soft targets for one two-way c2 mixture per column."""
    batch_size = alpha.shape[0]
    assert alpha.shape == partner_indices.shape == (batch_size,)
    assert alpha.dtype == torch.float32
    assert partner_indices.dtype == torch.long
    assert torch.all((0.0 <= alpha) & (alpha <= 1.0))
    assert torch.all((0 <= partner_indices) & (partner_indices < batch_size))

    columns = torch.arange(batch_size, device=alpha.device)
    targets = torch.zeros(
        (batch_size, batch_size),
        device=alpha.device,
        dtype=torch.float32,
    )
    targets[columns, columns] = alpha
    targets[partner_indices, columns] += 1.0 - alpha
    assert torch.allclose(targets.sum(dim=0), torch.ones_like(alpha))
    return targets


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


def _siglip_loss(logits, labels, batch_size):
    """sum candidate BCE per anchor, then average over the anchor batch."""
    assert logits.shape == labels.shape
    per_pair_loss = F.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
    )
    return per_pair_loss.sum() / batch_size, per_pair_loss


class DiscriminatorTrainer(L.LightningModule):
    def __init__(self, cfg, discriminator: FullyConvolutional3DSigLIP):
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

        self.accumulation_batches = accumulation_batches(
            cfg.train.dataset_batches_per_step
        )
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

    @property
    def pi_train(self):
        return float(self.discriminator.pi_train.item())

    @property
    def wandb_run(self):
        if not self.cfg.wandb.enabled:
            return None
        for trainer_logger in self.trainer.loggers:
            if trainer_logger.__class__.__name__ == "WandbLogger":
                return trainer_logger.experiment
        raise ValueError("Expected a WandbLogger in trainer.loggers")

    def on_fit_start(self):
        assert (
            self.trainer.accumulate_grad_batches == self.accumulation_batches
        ), "trainer accumulation must match dataset_batches_per_step"

    def _predict_pair_batch(
        self,
        c1,
        c2,
        pair_targets,
        pi_test,
    ):
        training_logits = self._score_pair_matrix(c1, c2)
        pmi = self.discriminator.pmi(training_logits)
        test_prior_log_odds = math.log(pi_test / (1.0 - pi_test))
        logits = pmi + test_prior_log_odds
        pred_p_paired = p_joint(pmi, pi_test)
        return pred_p_paired, pair_targets, logits

    def _score_pair_matrix(
        self,
        c1,
        c2,
    ):
        """encode both batches and return the raw B by B logit matrix."""
        emb_c1, emb_c2 = self.discriminator.encode_multiple([c1, c2])
        logit_matrix = self.discriminator.logit_matrix(
            emb_c1,
            emb_c2,
        )
        batch_size = c1.shape[0]
        assert logit_matrix.shape == (batch_size, batch_size, 1, 1, 1)
        return logit_matrix.reshape(batch_size, batch_size)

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
        dataset_name=None,
    ):
        due, iteration = self._batch_viz_due(split)
        if not due:
            return

        pred_label = (pred_p_paired >= 0.5).float()
        target_label = (labels >= 0.5).float()
        batch_size = labels.shape[0]
        batch_indices = torch.arange(batch_size, device=labels.device)
        indices_1 = batch_indices[:, None].expand(-1, batch_size).reshape(-1)
        indices_2 = batch_indices[None, :].expand(batch_size, -1).reshape(-1)
        pair_c2 = batch["c2"][indices_2]
        samplewise_info = {
            "indices_1": indices_1,
            "indices_2": indices_2,
            "pair_c2": pair_c2,
            "metrics": {
                "label": labels.reshape(-1),
                "pred_p_paired": pred_p_paired.reshape(-1),
                "pred_label": pred_label.reshape(-1),
                "absolute_error": (pred_p_paired - labels).abs().reshape(-1),
                "is_correct": (pred_label == target_label).float().reshape(-1),
            },
        }
        log_batch_viz(
            samplewise_info=samplewise_info,
            batch=batch,
            key_prefix=(
                f"{split}/{dataset_name}/batch_viz"
                if dataset_name is not None
                else f"{split}/batch_viz"
            ),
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
        dataset_name = batch["dataset_name"]
        assert dataset_name in self.cfg.train.dataset_batches_per_step
        assert self.cfg.train.dataset_batches_per_step[dataset_name] > 0
        batch_size = batch["c1"].shape[0]
        assert batch_size == self.cfg.train.micro_batch_size, (
            f"sampler produced {batch_size} patches, expected "
            f"{self.cfg.train.micro_batch_size}"
        )

        c1 = batch["c1"]
        c2 = batch["c2"]
        alpha = batch["mixup_alpha"]
        partner_indices = batch["mixup_partner_index"]
        pair_targets = _mixup_target_matrix(
            alpha=alpha,
            partner_indices=partner_indices,
        )
        mixup_alpha_mean = (
            alpha.mean() if alpha.shape[0] > 0 else c1.new_tensor(0.0)
        )

        training_logits = self._score_pair_matrix(c1, c2)
        loss, _ = _siglip_loss(
            training_logits,
            pair_targets,
            batch_size,
        )
        pred_p_paired = torch.sigmoid(training_logits)
        self.log(
            "train/siglip_loss",
            loss,
            on_step=True,
            prog_bar=True,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            f"train/{dataset_name}/siglip_loss",
            loss,
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        source_volume_count = batch["source_volume_count"]
        assert torch.all(source_volume_count == source_volume_count[0]), (
            "source_volume_count must match across the microbatch"
        )
        self.log(
            "train/source_volume_count",
            source_volume_count[0].float(),
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            f"train/{dataset_name}/source_volume_count",
            source_volume_count[0].float(),
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            "train/mixup_alpha",
            mixup_alpha_mean,
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            f"train/{dataset_name}/mixup_alpha",
            mixup_alpha_mean,
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        self._maybe_log_batch_viz(
            batch=batch,
            split="train",
            labels=pair_targets,
            pred_p_paired=pred_p_paired,
            dataset_name=dataset_name,
        )

        return loss

    def validation_step(self, batch, batch_idx):
        c1 = batch["c1"]
        c2 = batch["c2"]
        batch_size = c1.shape[0]
        pair_targets = torch.eye(
            batch_size,
            device=c1.device,
            dtype=torch.float32,
        )
        pred_p_paired, labels, logits = self._predict_pair_batch(
            c1,
            c2,
            pair_targets,
            pi_test=0.5,
        )
        loss, per_pair_siglip_loss = _siglip_loss(
            logits,
            labels,
            batch_size,
        )

        labels_int = labels.long().reshape(-1)
        pred_flat = pred_p_paired.reshape(-1)
        self.val_accuracy(pred_flat, labels_int)
        self.val_precision(pred_flat, labels_int)
        self.val_recall(pred_flat, labels_int)
        self.val_auroc(pred_flat, labels_int)
        pair_spacing = batch["spacing"][:, None, :].expand(
            batch_size,
            batch_size,
            -1,
        )
        self.val_spacing_outputs.append(
            {
                "pred_p_paired": pred_flat.detach().cpu(),
                "labels": labels.reshape(-1).detach().cpu(),
                "per_pair_siglip_loss": per_pair_siglip_loss.reshape(-1).detach().cpu(),
                "spacing": pair_spacing.reshape(-1, 3).detach().cpu(),
            }
        )

        self.log(
            "val/siglip_loss",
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
        per_pair_siglip_loss = torch.cat(
            [output["per_pair_siglip_loss"] for output in self.val_spacing_outputs],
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
            )
            spacing_key = spacing_to_name(spacing_value)
            for metric_name, metric_value in metrics.items():
                spacing_metric_log[f"val/by_spacing/{spacing_key}/{metric_name}"] = (
                    metric_value
                )
            spacing_metric_log[
                f"val/by_spacing/{spacing_key}/siglip_loss_per_pair"
            ] = (
                per_pair_siglip_loss[spacing_mask].mean()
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
            "train/siglip_loss",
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
