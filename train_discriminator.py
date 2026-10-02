import copy
import logging
import re
from pathlib import Path

import hydra
import lightning as L
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.profilers import AdvancedProfiler
from omegaconf import OmegaConf

from data.dataset import get_sampling_geometries, reset_cache
from data.registration import ensure_registration_dataset
from discriminator.fully_convolutional import (
    FullyConvolutional3DSigLIP,
    infer_negatives_per_positive,
)
from train.csv_logging import ResumableCSVLogger
from train.trainer import DiscriminatorTrainer
from train.local_logging import LocalCurvePlotCallback
from train.datasets import get_train_ds, get_val_ds, val_pixdim_choices
from train.multi_dataset import MultiDatasetTrainLoader, accumulation_batches
from train.spacing_batch_sampler import SpacingAwareBatchSampler
from utils.determinism import (
    make_torch_generator,
    make_worker_init_fn,
    seed_dataset_transforms,
    seed_everything,
)
from utils.runtime import log_traceback_and_finish_wandb

logger = logging.getLogger(__name__)

_HPC_CHECKPOINT_PATTERN = re.compile(r"hpc_ckpt_(?P<version>\d+)\.ckpt")


# allow maths in hydra variable resolution
OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def _get_spacing_batch_sampler(
    train_cfg,
    data_cfg,
    seed,
    generator_offset,
    dataset_size,
):
    spacing_cfg = data_cfg.data_pipeline.spacing.train
    variant_geometries = get_sampling_geometries(
        data_cfg,
        seed=seed,
        split="train",
    )
    assert len(variant_geometries) == dataset_size, (
        f"sampling geometry count {len(variant_geometries)} does not match "
        f"dataset size {dataset_size}"
    )
    return SpacingAwareBatchSampler(
        variant_geometries=variant_geometries,
        variant_schedule="random",
        spacing_mode=spacing_cfg.mode,
        const_spacing=OmegaConf.to_container(
            spacing_cfg.const.pixdim,
            resolve=True,
        ),
        discrete_spacings=OmegaConf.to_container(
            spacing_cfg.disc.pixdims,
            resolve=True,
        ),
        continuous_spacing_min=OmegaConf.to_container(
            spacing_cfg.cont.pixdim_min,
            resolve=True,
        ),
        continuous_spacing_max=OmegaConf.to_container(
            spacing_cfg.cont.pixdim_max,
            resolve=True,
        ),
        continuous_isotropic=spacing_cfg.cont.isotropic,
        continuous_distribution=spacing_cfg.cont.distribution,
        patch_size=OmegaConf.to_container(
            data_cfg.data_pipeline.patch_size,
            resolve=True,
        ),
        patch_count=data_cfg.data_pipeline.patching.count,
        target_patch_count=train_cfg.micro_batch_size,
        generator=make_torch_generator(seed, offset=generator_offset),
    )


def _get_val_batch_sampler(train_cfg, data_cfg, seed, dataset_size):
    variant_geometries = get_sampling_geometries(
        data_cfg,
        seed=seed,
        split="val",
    )
    assert len(variant_geometries) == dataset_size, (
        f"sampling geometry count {len(variant_geometries)} does not match "
        f"dataset size {dataset_size}"
    )
    return SpacingAwareBatchSampler(
        variant_geometries=variant_geometries,
        variant_schedule="fixed",
        spacing_mode="disc",
        discrete_spacings=val_pixdim_choices(data_cfg),
        patch_size=OmegaConf.to_container(
            data_cfg.data_pipeline.patch_size,
            resolve=True,
        ),
        patch_count=train_cfg.val_patches_per_volume,
        target_patch_count=train_cfg.val_micro_batch_size,
        generator=make_torch_generator(seed, offset=201),
        spacing_schedule="round_robin",
    )


def _get_dataloaders(cfg):
    train_cfg = cfg.train
    accumulation_batches(train_cfg.dataset_batches_per_step)

    active_dataset_names = [
        dataset_name
        for dataset_name, batch_count in train_cfg.dataset_batches_per_step.items()
        if batch_count > 0
    ]
    assert set(active_dataset_names) <= set(train_cfg.datasets), (
        "every active training dataset must have a dataset config"
    )

    reset_cache(train_cfg.validation_data)
    for dataset_name in active_dataset_names:
        reset_cache(train_cfg.datasets[dataset_name])

    # validation stays on the configured reference dataset. training datasets
    # each get their own dataset, sampler, loader, workers, and random state.
    val_ds = get_val_ds(
        train_cfg,
        data_cfg=train_cfg.validation_data,
        seed=cfg.seed,
        split="val",
    )
    seed_dataset_transforms(val_ds, seed=cfg.seed + 2000)

    train_loader_kwargs = OmegaConf.to_container(
        cfg.train.train_loader_kwargs, resolve=True
    )
    total_train_workers = train_loader_kwargs.pop("num_workers")
    assert total_train_workers % len(active_dataset_names) == 0, (
        "train num_workers must be divisible by the active dataset count"
    )
    train_loader_kwargs["num_workers"] = (
        total_train_workers // len(active_dataset_names)
    )
    val_loader_kwargs = OmegaConf.to_container(
        cfg.train.val_loader_kwargs, resolve=True
    )

    # dataloaders (stateful since we might checkpoint mid epoch)
    train_loaders = {}
    for dataset_index, dataset_name in enumerate(active_dataset_names):
        train_ds = get_train_ds(
            train_cfg,
            data_cfg=train_cfg.datasets[dataset_name],
            seed=cfg.seed,
            split="train",
        )
        seed_dataset_transforms(
            train_ds,
            seed=cfg.seed + 1000 + 100 * dataset_index,
        )
        train_loaders[dataset_name] = StatefulDataLoader(
            train_ds,
            batch_sampler=_get_spacing_batch_sampler(
                train_cfg=train_cfg,
                data_cfg=train_cfg.datasets[dataset_name],
                seed=cfg.seed,
                generator_offset=100 + 100 * dataset_index,
                dataset_size=len(train_ds),
            ),
            collate_fn=train_ds.get_collate_fn(),
            generator=make_torch_generator(
                cfg.seed,
                offset=101 + 100 * dataset_index,
            ),
            worker_init_fn=make_worker_init_fn(),
            **train_loader_kwargs,
        )
    train_loader = MultiDatasetTrainLoader(
        loaders=train_loaders,
        dataset_batches_per_step=train_cfg.dataset_batches_per_step,
    )
    val_loader = StatefulDataLoader(
        val_ds,
        batch_sampler=_get_val_batch_sampler(
            train_cfg=train_cfg,
            data_cfg=train_cfg.validation_data,
            seed=cfg.seed,
            dataset_size=len(val_ds),
        ),
        collate_fn=val_ds.get_collate_fn(),
        generator=make_torch_generator(cfg.seed, offset=200),
        worker_init_fn=make_worker_init_fn(),
        **val_loader_kwargs,
    )

    return train_loader, val_loader


def _get_trainer_kwargs(cfg):
    """derive accumulation and validation cadence from the dataset schedule."""
    trainer_kwargs = OmegaConf.to_container(
        cfg.train.trainer_kwargs,
        resolve=True,
    )
    assert "accumulate_grad_batches" not in trainer_kwargs
    assert "val_check_interval" not in trainer_kwargs
    accumulation_count = accumulation_batches(
        cfg.train.dataset_batches_per_step
    )
    trainer_kwargs["accumulate_grad_batches"] = accumulation_count
    trainer_kwargs["val_check_interval"] = (
        cfg.train.checkpoint.every_n_train_steps * accumulation_count
    )
    return trainer_kwargs


def _validate_training_patch_sizes(train_cfg, receptive_field):
    """require one valid descriptor per training and validation crop."""
    pipelines = {
        name: train_cfg.datasets[name].data_pipeline
        for name, count in train_cfg.dataset_batches_per_step.items()
        if count > 0
    }
    pipelines["validation"] = train_cfg.validation_data.data_pipeline
    for name, pipeline in pipelines.items():
        assert tuple(pipeline.patch_size) == (receptive_field,) * 3, (
            f"{name} patch_size={list(pipeline.patch_size)} must equal "
            f"the model receptive field {[receptive_field] * 3}"
        )


def _get_model(cfg):
    pytorch_module = FullyConvolutional3DSigLIP(
        loss=cfg.discriminator.loss,
        embedding_dim=cfg.discriminator.embedding_dim,
        blocks_per_stage=cfg.discriminator.blocks_per_stage,
        kernel_sizes=cfg.discriminator.kernel_sizes,
        pointwise_second_block=cfg.discriminator.pointwise_second_block,
        stage_channels=cfg.discriminator.stage_channels,
        n_negatives_per_positive=infer_negatives_per_positive(cfg),
        siglip_temp_init=cfg.discriminator.siglip_temp.init,
        siglip_temp_learnable=cfg.discriminator.siglip_temp.learnable,
        siglip_bias_init=cfg.discriminator.siglip_bias.init,
        siglip_bias_learnable=cfg.discriminator.siglip_bias.learnable,
    )
    logger.info(
        f"model params | total="
        f"{sum(parameter.numel() for parameter in pytorch_module.parameters()):,}"
    )
    _validate_training_patch_sizes(cfg.train, pytorch_module.receptive_field)
    lightning_module = DiscriminatorTrainer(cfg=cfg, discriminator=pytorch_module)
    return lightning_module


def _get_callbacks(cfg, out_dir):
    callbacks = []

    # log some progress to stdout slurm files
    progress_bar = RichProgressBar(leave=True)
    callbacks.append(progress_bar)

    # checkpointing
    monitor_enabled = {
        "val/registration_tre_mean_mm": (
            cfg.train.extensive_validation.registration.enabled
        ),
        "val/controlled_deformation_translation_fraction_monotonically_increasing": (
            cfg.train.extensive_validation.controlled_deformation.enabled
        ),
        "val/controlled_deformation_rotation_fraction_monotonically_increasing": (
            cfg.train.extensive_validation.controlled_deformation.enabled
        ),
        "val/controlled_deformation_nonlinear_fraction_monotonically_increasing": (
            cfg.train.extensive_validation.controlled_deformation.enabled
        ),
        "val/controlled_deformation_nonlinear_single_fraction_monotonically_increasing": (
            cfg.train.extensive_validation.controlled_deformation.enabled
        ),
    }
    checkpoint_callbacks = []
    for kwargs in cfg.train.checkpoint.kwargs_list:
        if kwargs.monitor in monitor_enabled and not monitor_enabled[kwargs.monitor]:
            continue
        checkpoint_callbacks.append(
            ModelCheckpoint(
                **kwargs,
                dirpath=out_dir / "checkpoints",
            )
        )
    callbacks += checkpoint_callbacks

    # early stopping
    if cfg.train.early_stopping.enabled:
        early_stopping_callback = EarlyStopping(
            **cfg.train.early_stopping.kwargs,
        )
        callbacks.append(early_stopping_callback)

    if cfg.local_logging.curves.enabled:
        callbacks.append(LocalCurvePlotCallback(output_dir=out_dir, cfg=cfg))

    return callbacks


def _latest_hpc_checkpoint(output_dir: Path) -> Path | None:
    """find lightning's newest automatic slurm requeue checkpoint."""
    checkpoints = []
    for checkpoint_path in output_dir.glob("hpc_ckpt_*.ckpt"):
        match = _HPC_CHECKPOINT_PATTERN.fullmatch(checkpoint_path.name)
        if match is not None:
            checkpoints.append((int(match.group("version")), checkpoint_path))

    if not checkpoints:
        return None
    return max(checkpoints)[1]


def _read_discriminator_checkpoint(checkpoint_path):
    """read discriminator state and retain metadata needed for validation."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    prefix = "discriminator."
    discriminator_state = {
        key.removeprefix(prefix): value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith(prefix)
    }
    assert discriminator_state, (
        f"checkpoint has no discriminator state: {checkpoint_path}"
    )
    return checkpoint, discriminator_state


def _load_discriminator_weights(model, checkpoint_path):
    """initialize only the discriminator from a training checkpoint.

    optimizer, scheduler, trainer, callback, and dataloader state start fresh.
    """
    checkpoint, discriminator_state = _read_discriminator_checkpoint(
        checkpoint_path
    )
    model.discriminator.load_state_dict(discriminator_state)
    return checkpoint


def _assert_trained_siglip_checkpoint(checkpoint, checkpoint_path):
    assert int(checkpoint.get("global_step", 0)) > 0, (
        "pretrained embedding alignment requires a trained SigLIP checkpoint "
        f"with global_step > 0: {checkpoint_path}"
    )


def _set_pretrained_reference_from_current_weights(
    model,
    checkpoint,
    checkpoint_path,
):
    _assert_trained_siglip_checkpoint(checkpoint, checkpoint_path)
    model.set_pretrained_reference(copy.deepcopy(model.discriminator))


def _load_pretrained_reference(model, checkpoint_path):
    """rebuild the immutable source encoder when the main model resumes."""
    checkpoint, discriminator_state = _read_discriminator_checkpoint(
        checkpoint_path
    )
    _assert_trained_siglip_checkpoint(checkpoint, checkpoint_path)
    reference_discriminator = copy.deepcopy(model.discriminator)
    reference_discriminator.load_state_dict(discriminator_state)
    model.set_pretrained_reference(reference_discriminator)


def _get_checkpoint(cfg, output_dir, model=None):
    alignment_cfg = cfg.train.aux_loss.pretrained_embedding_alignment
    pretrained_reference_required = (
        alignment_cfg.enabled or alignment_cfg.measure_cosine_similarity
    )
    if pretrained_reference_required:
        assert cfg.train.resume.enabled and cfg.train.resume.model_weights_only, (
            "pretrained embedding comparison requires weights-only "
            "initialization from a trained SigLIP checkpoint"
        )
        assert model is not None, (
            "model is required to initialize the pretrained reference encoder"
        )

    hpc_checkpoint = _latest_hpc_checkpoint(output_dir)
    if hpc_checkpoint is not None:
        if pretrained_reference_required:
            _load_pretrained_reference(
                model,
                Path(cfg.train.resume.ckpt_path),
            )
        logger.info(f"Resuming from Lightning HPC checkpoint {hpc_checkpoint}")
        return str(hpc_checkpoint)

    # train from scratch if disabled
    if not cfg.train.resume.enabled:
        return None

    cp_path = Path(cfg.train.resume.ckpt_path)
    if cfg.train.resume.model_weights_only:
        assert model is not None, "model is required for weights-only initialization"
        assert not cfg.train.resume.reinit_earlystopping, (
            "weights-only initialization cannot reinitialize early stopping"
        )
        logger.info(f"Initializing discriminator weights from {cp_path}")
        checkpoint = _load_discriminator_weights(model, cp_path)
        if pretrained_reference_required:
            _set_pretrained_reference_from_current_weights(
                model,
                checkpoint,
                cp_path,
            )
        return None

    # if no modifications are needed, just return the old run's checkpoint path
    if not cfg.train.resume.reinit_earlystopping:
        return str(cp_path)

    # load old run's checkpoint
    cp = torch.load(cp_path, map_location="cpu", weights_only=False)

    # scrap early stopping state because they store constant patience param in there for some reason
    new_es_state = EarlyStopping(
        **cfg.train.early_stopping,
    ).state_dict()
    es_keys = [
        callback_key
        for callback_key in cp["callbacks"]
        if callback_key.startswith("EarlyStopping{")
    ]
    assert (
        len(es_keys) == 1
    ), "current implementation assumes one early stopping callback"
    cp["callbacks"][es_keys[0]] = new_es_state

    # store modified checkpoint
    new_cp_path = output_dir / "checkpoints" / "resume.ckpt"
    new_cp_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cp, new_cp_path)

    return str(new_cp_path)


def _get_wandb_logger(cfg):
    wandb_kwargs = OmegaConf.to_container(cfg.wandb, resolve=True)
    del wandb_kwargs["enabled"]
    wandb_kwargs["group"] = (
        cfg.run.id
    )  # we want to set the same in validation runs later
    if cfg.train.resume.enabled and cfg.train.resume.wandb_run_id is not None:
        wandb_kwargs["id"] = cfg.train.resume.wandb_run_id
        wandb_kwargs["version"] = cfg.train.resume.wandb_run_id
        wandb_kwargs["resume"] = "must"
    elif HydraConfig.get().mode.name == "MULTIRUN":
        job_num = HydraConfig.get().job.num
        wandb_kwargs["name"] = f"{wandb_kwargs['name']}_{job_num}"
        wandb_kwargs["id"] = f"{wandb_kwargs['id']}_{job_num}"
        wandb_kwargs["version"] = wandb_kwargs["id"]

    return WandbLogger(
        **wandb_kwargs,
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def _get_loggers(cfg, output_dir):
    loggers = []
    if cfg.wandb.enabled:
        loggers.append(_get_wandb_logger(cfg))
    if cfg.local_logging.csv.enabled:
        loggers.append(
            ResumableCSVLogger(
                save_dir=output_dir,
                name=cfg.local_logging.csv.name,
                version="",
            )
        )
    return loggers


def _get_profiler(cfg, output_dir):
    if not cfg.train.profiler.cprofiler:
        return None

    return AdvancedProfiler(dirpath=output_dir / "profiler", filename="cprofile")


@hydra.main(
    version_base="1.3",
    config_path=str(Path(__file__).parent / "config"),
    config_name="pipeline",
)
def main(cfg):
    with log_traceback_and_finish_wandb(
        logger=logger,
        error_message=f"Training job failed | run_id={cfg.run.id}",
        finish_wandb=cfg.wandb.enabled,
    ):
        seed_everything(cfg)
        torch.set_float32_matmul_precision(cfg.train.matmul_precision)
        model = _get_model(cfg)

        output_dir = Path(HydraConfig.get().runtime.output_dir)

        registration_cfg = cfg.train.extensive_validation.registration
        if registration_cfg.enabled:
            ensure_registration_dataset(
                registration_cfg.data,
                seed=cfg.seed,
                split=registration_cfg.dataset.split,
            )

        loggers = _get_loggers(cfg, output_dir)
        train_loader, val_loader = _get_dataloaders(cfg)
        callbacks = _get_callbacks(cfg, output_dir)
        resume_ckpt_path = _get_checkpoint(cfg, output_dir, model=model)
        profiler = _get_profiler(cfg, output_dir)

        trainer = L.Trainer(
            **_get_trainer_kwargs(cfg),
            default_root_dir=output_dir,
            callbacks=callbacks,
            logger=loggers,
            profiler=profiler,
        )
        trainer.fit(
            model=model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=resume_ckpt_path,
            weights_only=False,
        )


if __name__ == "__main__":
    main()
