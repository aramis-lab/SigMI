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


def _infonce_loss(logits, labels, batch_size):
    """average row and column cross entropy against diagonal matches.

    logits already contain the model's learned scale; no extra temperature.
    """
    assert logits.shape == labels.shape == (batch_size, batch_size)
    assert torch.equal(
        labels, torch.eye(batch_size, device=labels.device, dtype=labels.dtype),
    )
    targets = torch.arange(batch_size, device=logits.device)
    row_loss = F.cross_entropy(logits, targets, reduction="none")
    column_loss = F.cross_entropy(logits.T, targets, reduction="none")
    anchor_loss = 0.5 * (row_loss + column_loss)
    return anchor_loss.mean(), torch.diag(anchor_loss)


def _stop_gradient_for_modalities(embeddings, modalities, stop_modalities):
    """detach selected batch rows while preserving gradients for other rows."""
    assert len(modalities) == embeddings.shape[0]
    stop_modalities = set(stop_modalities)
    if not stop_modalities:
        return embeddings

    stop_mask = torch.tensor(
        [modality in stop_modalities for modality in modalities],
        device=embeddings.device,
        dtype=torch.bool,
    )
    stop_mask = stop_mask.reshape(
        embeddings.shape[0],
        *([1] * (embeddings.ndim - 1)),
    )
    return torch.where(stop_mask, embeddings.detach(), embeddings)


def _embedding_alignment_loss(student_embeddings, reference_embeddings):
    """mean cosine distance between matching channel-first embeddings."""
    assert student_embeddings.shape == reference_embeddings.shape
    assert student_embeddings.shape[0] > 0
    cosine_similarity = F.cosine_similarity(
        student_embeddings,
        reference_embeddings,
        dim=1,
    )
    return (1.0 - cosine_similarity).mean()


def _matched_pair_cosine_similarity(embeddings_c1, embeddings_c2):
    """mean cosine similarity for corresponding c1 and c2 embeddings."""
    assert embeddings_c1.shape == embeddings_c2.shape
    assert embeddings_c1.shape[0] > 0
    return F.cosine_similarity(
        embeddings_c1,
        embeddings_c2,
        dim=1,
    ).mean()


class DiscriminatorTrainer(L.LightningModule):
    def __init__(self, cfg, discriminator: FullyConvolutional3DSigLIP):
        super().__init__()
        self.cfg = cfg
        self.discriminator = discriminator
        self.loss_name = cfg.discriminator.loss
        assert self.loss_name in ("siglip", "infonce")
        if self.loss_name == "infonce":
            assert not cfg.train.mixup.enabled, "InfoNCE requires mixup to be disabled"
        # Keep the reference encoder outside the registered module tree. It is
        # immutable source-checkpoint state, not trainable or checkpoint state.
        self._pretrained_reference = []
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
        stop_modalities = list(cfg.train.modality_gradients.stop_modalities)
        assert len(stop_modalities) == len(set(stop_modalities)), (
            "modality_gradients.stop_modalities must be unique"
        )
        alignment_cfg = cfg.train.aux_loss.pretrained_embedding_alignment
        assert alignment_cfg.weight >= 0.0, (
            "aux_loss.pretrained_embedding_alignment.weight must be non-negative"
        )
        alignment_modalities = list(alignment_cfg.modalities)
        assert len(alignment_modalities) == len(set(alignment_modalities)), (
            "aux_loss.pretrained_embedding_alignment.modalities must be unique"
        )
        if alignment_cfg.enabled or alignment_cfg.measure_cosine_similarity:
            assert alignment_modalities, (
                "pretrained embedding comparison requires at least one modality"
            )
            assert cfg.train.resume.enabled and cfg.train.resume.model_weights_only, (
                "pretrained embedding comparison requires weights-only "
                "initialization from a trained SigLIP checkpoint"
            )
        if alignment_cfg.enabled:
            assert alignment_cfg.weight > 0.0, (
                "enabled pretrained embedding alignment requires positive weight"
            )

    @property
    def pi_train(self):
        return float(self.discriminator.pi_train.item())

    @property
    def pretrained_reference(self):
        if not self._pretrained_reference:
            return None
        return self._pretrained_reference[0]

    def set_pretrained_reference(self, reference_discriminator):
        """attach one immutable encoder captured from the source checkpoint."""
        alignment_cfg = self.cfg.train.aux_loss.pretrained_embedding_alignment
        assert alignment_cfg.enabled or alignment_cfg.measure_cosine_similarity
        assert self.pretrained_reference is None, (
            "pretrained reference encoder is already initialized"
        )
        reference_discriminator.requires_grad_(False)
        reference_discriminator.eval()
        self._pretrained_reference.append(reference_discriminator)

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
        training_logits, _ = self._score_pair_matrix(c1, c2)
        if self.loss_name == "infonce":
            probabilities = 0.5 * (
                training_logits.softmax(dim=0) + training_logits.softmax(dim=1)
            )
            return probabilities, pair_targets, training_logits
        pmi = self.discriminator.pmi(training_logits)
        test_prior_log_odds = math.log(pi_test / (1.0 - pi_test))
        logits = pmi + test_prior_log_odds
        pred_p_paired = p_joint(pmi, pi_test)
        return pred_p_paired, pair_targets, logits

    def _contrastive_loss(self, logits, labels, batch_size):
        """apply the configured objective to the same candidate matrix."""
        if self.loss_name == "infonce":
            return _infonce_loss(logits, labels, batch_size)
        return _siglip_loss(logits, labels, batch_size)

    def _score_pair_matrix(
        self,
        c1,
        c2,
        modalities_c1=None,
        modalities_c2=None,
    ):
        """encode both batches and return the raw B by B logit matrix."""
        emb_c1, emb_c2 = self.discriminator.encode_multiple([c1, c2])
        raw_embeddings = (emb_c1, emb_c2)
        if modalities_c1 is not None or modalities_c2 is not None:
            assert modalities_c1 is not None and modalities_c2 is not None
            stop_modalities = self.cfg.train.modality_gradients.stop_modalities
            emb_c1 = _stop_gradient_for_modalities(
                emb_c1,
                modalities_c1,
                stop_modalities,
            )
            emb_c2 = _stop_gradient_for_modalities(
                emb_c2,
                modalities_c2,
                stop_modalities,
            )
        logit_matrix = self.discriminator.logit_matrix(
            emb_c1,
            emb_c2,
        )
        batch_size = c1.shape[0]
        assert logit_matrix.shape == (batch_size, batch_size, 1, 1, 1)
        return logit_matrix.reshape(batch_size, batch_size), raw_embeddings

    def _pretrained_alignment_distance(
        self,
        volumes,
        student_embeddings,
        modalities,
    ):
        alignment_cfg = self.cfg.train.aux_loss.pretrained_embedding_alignment
        if not (
            alignment_cfg.enabled or alignment_cfg.measure_cosine_similarity
        ):
            return student_embeddings[0].new_zeros(())

        reference = self.pretrained_reference
        assert reference is not None, (
            "pretrained reference must be initialized from the source checkpoint"
        )
        selected_modalities = set(alignment_cfg.modalities)
        selected_volumes = []
        selected_student_embeddings = []
        for volume_batch, embedding_batch, batch_modalities in zip(
            volumes,
            student_embeddings,
            modalities,
            strict=True,
        ):
            assert len(batch_modalities) == volume_batch.shape[0]
            selection = torch.tensor(
                [modality in selected_modalities for modality in batch_modalities],
                device=volume_batch.device,
                dtype=torch.bool,
            )
            if selection.any():
                selected_volumes.append(volume_batch[selection])
                selected_student_embeddings.append(embedding_batch[selection])

        if not selected_volumes:
            return student_embeddings[0].new_zeros(())

        reference.to(selected_volumes[0].device)
        reference.eval()
        with torch.no_grad():
            reference_embeddings = reference.encode(
                torch.cat(selected_volumes, dim=0)
            )
        return _embedding_alignment_loss(
            torch.cat(selected_student_embeddings, dim=0),
            reference_embeddings,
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

        training_logits, student_embeddings = self._score_pair_matrix(
            c1,
            c2,
            modalities_c1=batch["modality_c1"],
            modalities_c2=batch["modality_c2"],
        )
        contrastive_loss, _ = self._contrastive_loss(
            training_logits,
            pair_targets,
            batch_size,
        )
        with torch.no_grad():
            matched_pair_cosine_similarity = _matched_pair_cosine_similarity(
                *student_embeddings,
            )
        alignment_cfg = self.cfg.train.aux_loss.pretrained_embedding_alignment
        alignment_inputs = {
            "volumes": (c1, c2),
            "student_embeddings": student_embeddings,
            "modalities": (batch["modality_c1"], batch["modality_c2"]),
        }
        if alignment_cfg.enabled:
            alignment_distance = self._pretrained_alignment_distance(
                **alignment_inputs,
            )
        else:
            with torch.no_grad():
                alignment_distance = self._pretrained_alignment_distance(
                    **alignment_inputs,
                )
        alignment_loss = (
            alignment_distance
            if alignment_cfg.enabled
            else alignment_distance.new_zeros(())
        )
        loss = (
            contrastive_loss
            + alignment_cfg.weight * alignment_loss
        )
        pred_p_paired = (
            0.5 * (training_logits.softmax(dim=0) + training_logits.softmax(dim=1))
            if self.loss_name == "infonce"
            else torch.sigmoid(training_logits)
        )
        self.log(
            f"train/{self.loss_name}_loss",
            contrastive_loss,
            on_step=True,
            prog_bar=True,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            f"train/{dataset_name}/{self.loss_name}_loss",
            contrastive_loss,
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            "train/matched_pair_cosine_similarity",
            matched_pair_cosine_similarity,
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            f"train/{dataset_name}/matched_pair_cosine_similarity",
            matched_pair_cosine_similarity,
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        if alignment_cfg.measure_cosine_similarity:
            pretrained_reference_cosine_similarity = 1.0 - alignment_distance
            self.log(
                "train/pretrained_reference_cosine_similarity",
                pretrained_reference_cosine_similarity,
                on_step=True,
                prog_bar=False,
                logger=True,
                batch_size=batch_size,
            )
            self.log(
                f"train/{dataset_name}/pretrained_reference_cosine_similarity",
                pretrained_reference_cosine_similarity,
                on_step=True,
                prog_bar=False,
                logger=True,
                batch_size=batch_size,
            )
        self.log(
            "train/aux_loss/pretrained_embedding_alignment",
            alignment_loss,
            on_step=True,
            prog_bar=False,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            f"train/{dataset_name}/aux_loss/pretrained_embedding_alignment",
            alignment_loss,
            on_step=True,
            prog_bar=False,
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
            f"train/{dataset_name}/loss",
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
        patches_per_volume = batch_size / source_volume_count[0].float()
        for prefix in ("train", f"train/{dataset_name}"):
            self.log(
                f"{prefix}/patches_per_volume",
                patches_per_volume,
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
        loss, per_pair_loss = self._contrastive_loss(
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
                "per_pair_loss": per_pair_loss.reshape(-1).detach().cpu(),
                "spacing": pair_spacing.reshape(-1, 3).detach().cpu(),
            }
        )

        self.log(
            f"val/{self.loss_name}_loss",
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
        per_pair_loss = torch.cat(
            [output["per_pair_loss"] for output in self.val_spacing_outputs],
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
                f"val/by_spacing/{spacing_key}/{self.loss_name}_loss_per_pair"
            ] = (
                per_pair_loss[spacing_mask].mean()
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
            f"train/{self.loss_name}_loss",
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
            parameters=[
                {
                    "params": [
                        parameter
                        for name, parameter in self.discriminator.named_parameters()
                        if name not in ("siglip_log_temp", "siglip_bias")
                    ],
                },
                {
                    "params": [
                        parameter
                        for name, parameter in self.discriminator.named_parameters()
                        if name in ("siglip_log_temp", "siglip_bias")
                    ],
                    "weight_decay": self.cfg.train.optimizer.head_weight_decay,
                },
            ],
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
