import math
import re
from pathlib import Path
from types import SimpleNamespace

import lightning as L
import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning.fabric.plugins.io import TorchCheckpointIO
from omegaconf import OmegaConf
from torch.utils.data import default_collate
from torchdata.stateful_dataloader import StatefulDataLoader

from discriminator.fully_convolutional import FullyConvolutional3DSigLIP
from data.batch_transform import SpacingBatchIndex
from train.multi_dataset import MultiDatasetTrainLoader
from train.spacing_batch_sampler import SpacingAwareBatchSampler
from train_discriminator import (
    _get_callbacks,
    _get_model,
    _validate_training_patch_sizes,
    _get_checkpoint,
    _get_dataloaders,
    _get_trainer_kwargs,
    _load_discriminator_weights,
)


class ReferenceModelStub:
    def __init__(self, discriminator):
        self.discriminator = discriminator
        self.pretrained_reference = None

    def set_pretrained_reference(self, reference_discriminator):
        reference_discriminator.requires_grad_(False)
        reference_discriminator.eval()
        self.pretrained_reference = reference_discriminator


def _checkpoint_cfg(checkpoint_path, model_weights_only):
    return SimpleNamespace(
        train=SimpleNamespace(
            aux_loss=SimpleNamespace(
                pretrained_embedding_alignment=SimpleNamespace(
                    enabled=False,
                    measure_cosine_similarity=False,
                ),
            ),
            resume=SimpleNamespace(
                enabled=True,
                ckpt_path=str(checkpoint_path),
                model_weights_only=model_weights_only,
                reinit_earlystopping=False,
            ),
        )
    )


def _alignment_checkpoint_cfg(checkpoint_path):
    return SimpleNamespace(
        train=SimpleNamespace(
            aux_loss=SimpleNamespace(
                pretrained_embedding_alignment=SimpleNamespace(
                    enabled=True,
                    measure_cosine_similarity=False,
                ),
            ),
            resume=SimpleNamespace(
                enabled=True,
                ckpt_path=str(checkpoint_path),
                model_weights_only=True,
                reinit_earlystopping=False,
            ),
        )
    )


def test_full_training_checkpoint_loads_spacing_batch_indices(tmp_path):
    checkpoint_path = tmp_path / "hpc.ckpt"
    checkpoint_io = TorchCheckpointIO()
    checkpoint_io.save_checkpoint(
        {
            "global_step": 1000,
            "batch_index": SpacingBatchIndex(
                index=3,
                variant_index=2,
                spacing=(1.0, 2.0, 3.0),
            ),
        },
        checkpoint_path,
    )

    checkpoint = checkpoint_io.load_checkpoint(
        checkpoint_path,
        weights_only=False,
    )

    assert checkpoint["batch_index"] == SpacingBatchIndex(
        index=3,
        variant_index=2,
        spacing=(1.0, 2.0, 3.0),
    )


def test_get_checkpoint_prefers_latest_lightning_hpc_checkpoint(tmp_path):
    original_checkpoint = tmp_path / "original.ckpt"
    original_checkpoint.touch()
    (tmp_path / "hpc_ckpt_2.ckpt").touch()
    expected_checkpoint = tmp_path / "hpc_ckpt_10.ckpt"
    expected_checkpoint.touch()
    (tmp_path / "hpc_ckpt_invalid.ckpt").touch()
    cfg = _checkpoint_cfg(original_checkpoint, model_weights_only=True)

    assert _get_checkpoint(cfg, tmp_path) == str(expected_checkpoint)


def test_get_checkpoint_uses_configured_resume_without_hpc_checkpoint(tmp_path):
    original_checkpoint = tmp_path / "original.ckpt"
    cfg = _checkpoint_cfg(original_checkpoint, model_weights_only=False)

    assert _get_checkpoint(cfg, tmp_path) == str(original_checkpoint)


def test_load_discriminator_weights_ignores_other_lightning_state(tmp_path):
    source = torch.nn.Linear(3, 2)
    target = torch.nn.Linear(3, 2)
    checkpoint_path = tmp_path / "source.ckpt"
    torch.save(
        {
            "state_dict": {
                **{
                    f"discriminator.{key}": value
                    for key, value in source.state_dict().items()
                },
                "val_accuracy.unrelated_state": torch.tensor(3.0),
            },
            "optimizer_states": [{"ignored": True}],
            "global_step": 100_000,
        },
        checkpoint_path,
    )
    model = SimpleNamespace(discriminator=target)

    _load_discriminator_weights(model, checkpoint_path)

    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.bias, source.bias)


def test_get_checkpoint_loads_only_model_weights(tmp_path):
    source = torch.nn.Linear(3, 2)
    target = torch.nn.Linear(3, 2)
    checkpoint_path = tmp_path / "source.ckpt"
    torch.save(
        {
            "state_dict": {
                f"discriminator.{key}": value
                for key, value in source.state_dict().items()
            },
            "global_step": 100_000,
        },
        checkpoint_path,
    )
    cfg = _checkpoint_cfg(checkpoint_path, model_weights_only=True)
    model = SimpleNamespace(discriminator=target)

    resume_checkpoint = _get_checkpoint(cfg, tmp_path, model=model)

    assert resume_checkpoint is None
    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.bias, source.bias)


def test_weights_only_initialization_captures_frozen_pretrained_reference(tmp_path):
    source = torch.nn.Linear(3, 2)
    target = torch.nn.Linear(3, 2)
    checkpoint_path = tmp_path / "source.ckpt"
    torch.save(
        {
            "state_dict": {
                f"discriminator.{key}": value
                for key, value in source.state_dict().items()
            },
            "global_step": 100_000,
        },
        checkpoint_path,
    )
    model = ReferenceModelStub(target)

    resume_checkpoint = _get_checkpoint(
        _alignment_checkpoint_cfg(checkpoint_path),
        tmp_path,
        model=model,
    )

    assert resume_checkpoint is None
    assert model.pretrained_reference is not model.discriminator
    assert torch.equal(model.discriminator.weight, source.weight)
    assert torch.equal(model.pretrained_reference.weight, source.weight)
    assert all(
        parameter.requires_grad is False
        for parameter in model.pretrained_reference.parameters()
    )


def test_cosine_measurement_captures_reference_without_alignment_loss(tmp_path):
    source = torch.nn.Linear(3, 2)
    target = torch.nn.Linear(3, 2)
    checkpoint_path = tmp_path / "source.ckpt"
    torch.save(
        {
            "state_dict": {
                f"discriminator.{key}": value
                for key, value in source.state_dict().items()
            },
            "global_step": 100_000,
        },
        checkpoint_path,
    )
    cfg = _alignment_checkpoint_cfg(checkpoint_path)
    alignment_cfg = cfg.train.aux_loss.pretrained_embedding_alignment
    alignment_cfg.enabled = False
    alignment_cfg.measure_cosine_similarity = True
    model = ReferenceModelStub(target)

    resume_checkpoint = _get_checkpoint(cfg, tmp_path, model=model)

    assert resume_checkpoint is None
    assert torch.equal(model.discriminator.weight, source.weight)
    assert torch.equal(model.pretrained_reference.weight, source.weight)


def test_pretrained_alignment_rejects_untrained_source_checkpoint(tmp_path):
    source = torch.nn.Linear(3, 2)
    checkpoint_path = tmp_path / "source.ckpt"
    torch.save(
        {
            "state_dict": {
                f"discriminator.{key}": value
                for key, value in source.state_dict().items()
            },
            "global_step": 0,
        },
        checkpoint_path,
    )
    model = ReferenceModelStub(torch.nn.Linear(3, 2))

    with pytest.raises(AssertionError, match="trained SigLIP checkpoint"):
        _get_checkpoint(
            _alignment_checkpoint_cfg(checkpoint_path),
            tmp_path,
            model=model,
        )


def test_hpc_resume_rebuilds_reference_from_original_pretrained_checkpoint(tmp_path):
    source = torch.nn.Linear(3, 2)
    checkpoint_path = tmp_path / "source.ckpt"
    torch.save(
        {
            "state_dict": {
                f"discriminator.{key}": value
                for key, value in source.state_dict().items()
            },
            "global_step": 100_000,
        },
        checkpoint_path,
    )
    hpc_checkpoint = tmp_path / "hpc_ckpt_1.ckpt"
    hpc_checkpoint.touch()
    model = ReferenceModelStub(torch.nn.Linear(3, 2))

    resume_checkpoint = _get_checkpoint(
        _alignment_checkpoint_cfg(checkpoint_path),
        tmp_path,
        model=model,
    )

    assert resume_checkpoint == str(hpc_checkpoint)
    assert torch.equal(model.pretrained_reference.weight, source.weight)


def test_default_config_resolves_validation_sampling_and_schedule():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    assert cfg.train.val_micro_batch_size == 16
    assert cfg.train.val_micro_batch_size % cfg.train.val_patches_per_volume == 0
    validation_pipeline = cfg.train.validation_data.data_pipeline
    assert validation_pipeline.spacing.val.pixdim_min == [1.5, 1.5, 1.5]
    assert validation_pipeline.spacing.val.pixdim_max == [3.0, 3.0, 3.0]
    assert validation_pipeline.spacing.val.num_spacings == 3
    assert cfg.train.val_patches_per_volume == 8
    assert "batch_size" not in cfg.train.val_loader_kwargs
    assert "drop_last" not in cfg.train.val_loader_kwargs
    assert cfg.train.num_validation_epochs == 50
    assert cfg.train.trainer_kwargs.max_steps == 100000
    trainer_kwargs = _get_trainer_kwargs(cfg)
    assert trainer_kwargs["val_check_interval"] == (
        cfg.train.checkpoint.every_n_train_steps
        * trainer_kwargs["accumulate_grad_batches"]
    )
    assert trainer_kwargs["accumulate_grad_batches"] == 4
    assert cfg.train.checkpoint.every_n_train_steps == (
        cfg.train.trainer_kwargs.max_steps // cfg.train.num_validation_epochs
    )
    assert cfg.train.checkpoint.kwargs_list[0].monitor == "step"
    assert cfg.train.checkpoint.kwargs_list[0].save_top_k == 3
    extensive_cfg = cfg.train.extensive_validation
    assert extensive_cfg.start_step == 80000
    assert extensive_cfg.every_n_train_steps == 2000
    assert (
        (cfg.train.trainer_kwargs.max_steps - extensive_cfg.start_step)
        // extensive_cfg.every_n_train_steps
        + 1
        == 11
    )
    registration_cfg = extensive_cfg.registration
    assert registration_cfg.enabled is False
    registration_selection = registration_cfg.dataset
    assert registration_selection.sample_ids is None
    assert registration_selection.n_samples == 10
    assert registration_selection.transform_types == ["deformable"]
    assert registration_cfg.data.registration.output_dir.endswith(
        "/ds/registration/synthetic"
    )
    assert registration_cfg.metric.name == "sigmi"
    assert set(registration_cfg.metric) == {
        "name",
        "stride",
        "cost_volume",
        "inference_dtype",
        "memory_efficient_stride",
        "checkpoint_dir",
        "checkpoint_glob",
        "snapshot_dir",
        "config_path",
    }
    assert registration_cfg.metric.stride == 1
    assert registration_cfg.solver.name == "multires_svf"
    assert registration_cfg.visualization.max_samples == 10
    assert "step_indices" not in registration_cfg.visualization
    controlled_cfg = extensive_cfg.controlled_deformation
    assert controlled_cfg.enabled is False
    assert controlled_cfg.data.name == "synthetic"
    assert controlled_cfg.dataset.split == "val"
    assert controlled_cfg.dataset.n_samples is None
    assert "source_margin_voxels" not in controlled_cfg.dataset
    assert (
        controlled_cfg.deformations.nonlinear.control_point_magnitudes_voxels
        == [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 7, 8]
    )
    assert controlled_cfg.deformations.nonlinear_single.enabled is True
    assert (
        controlled_cfg.deformations.nonlinear_single.midpoint_offset_magnitudes_voxels
        == [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 7, 8]
    )
    assert cfg.eval.cbr.data.name == "synthetic"
    assert cfg.eval.km.data.name == "synthetic"
    assert cfg.eval.registration.data.name == "upenn-gbm"
    assert cfg.eval.registration.data.registration.output_dir.endswith(
        "/ds/registration/upenn-gbm"
    )
    assert cfg.discriminator.embedding_dim == 128
    assert cfg.discriminator.siglip_temp.init == pytest.approx(10.0)
    assert cfg.discriminator.siglip_temp.learnable is True
    assert cfg.discriminator.siglip_bias.init == pytest.approx(-math.log(31.0))
    assert cfg.discriminator.siglip_bias.learnable is True
    assert "architecture" not in cfg.discriminator
    assert "encoder" not in cfg.discriminator
    assert cfg.train.lr_scheduler.type == "cosine_annealing"
    assert cfg.train.lr_scheduler.kwargs.T_max == 100000
    assert set(cfg.train.mixup) == {
        "enabled",
        "distribution",
        "alpha_min",
        "alpha_max",
    }
    assert cfg.train.mixup.enabled is False
    assert cfg.train.mixup.distribution == "uniform"
    assert cfg.train.mixup.alpha_min == pytest.approx(0.0)
    assert cfg.train.mixup.alpha_max == pytest.approx(1.0)
    assert cfg.train.modality_gradients.stop_modalities == []
    alignment_cfg = cfg.train.aux_loss.pretrained_embedding_alignment
    assert alignment_cfg.enabled is False
    assert alignment_cfg.measure_cosine_similarity is False
    assert alignment_cfg.modalities == []
    assert alignment_cfg.weight == pytest.approx(1.0)
    assert cfg.train.resume.model_weights_only is False
    masking_cfg = cfg.train.datasets.synthetic.data_pipeline.train_aug.masking
    assert masking_cfg.prob == pytest.approx(0.3)
    assert masking_cfg.scenario_probabilities.same_both == pytest.approx(0.0)
    assert masking_cfg.scenario_probabilities.one == pytest.approx(0.0)
    assert masking_cfg.scenario_probabilities.different_both == pytest.approx(1.0)
    assert masking_cfg.fill_value == pytest.approx(0.0)
    assert masking_cfg.minimum_intersection_fraction == pytest.approx(0.25)
    assert masking_cfg.nonlinear_deformation.amplitude_min == pytest.approx(0.15)
    assert masking_cfg.nonlinear_deformation.amplitude_max == pytest.approx(3.0)
    assert "data" not in cfg


def test_siglip_bias_init_tracks_train_microbatch_size():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        default_cfg = compose(config_name="pipeline", overrides=["run.name=test"])
        smaller_microbatch_cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "train.micro_batch_size=8",
            ],
        )
    OmegaConf.resolve(default_cfg)
    OmegaConf.resolve(smaller_microbatch_cfg)

    assert default_cfg.discriminator.siglip_bias.init == pytest.approx(-math.log(31))
    assert smaller_microbatch_cfg.discriminator.siglip_bias.init == pytest.approx(
        -math.log(7)
    )


def test_default_config_uses_separate_dataset_pipeline_instances():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    synthetic_pipeline = cfg.train.datasets.synthetic.data_pipeline
    synthetic_us_pipeline = cfg.train.datasets.synthetic_us.data_pipeline
    assert "data_pipeline" not in cfg.train
    assert synthetic_pipeline.spacing.train.mode == "cont"
    assert synthetic_pipeline.spacing.train.cont.pixdim_min == [1.5, 1.5, 1.5]
    assert synthetic_pipeline.spacing.train.cont.pixdim_max == [3.0, 3.0, 3.0]
    assert synthetic_pipeline.spacing.train.cont.distribution == "uniform"
    assert synthetic_us_pipeline.spacing.train.mode == "cont"
    assert synthetic_us_pipeline.spacing.train.cont.pixdim_min == [1.0, 1.0, 1.0]
    assert synthetic_us_pipeline.spacing.train.cont.pixdim_max == [2.0, 2.0, 2.0]
    assert synthetic_us_pipeline.spacing.train.cont.distribution == "uniform"
    assert synthetic_us_pipeline.spacing.val.pixdim_min == [1.0, 1.0, 1.0]
    assert synthetic_us_pipeline.spacing.val.pixdim_max == [2.0, 2.0, 2.0]
    assert cfg.train.datasets.synthetic_us.splits == {
        "train": 0.85,
        "val": 0.05,
        "test": 0.1,
    }
    assert cfg.train.datasets.synthetic_us.metadata.file.endswith(
        "synthetic_us_85-5-10.json"
    )
    assert (
        cfg.train.datasets.synthetic.preprocessing.crop_foreground.enabled is False
    )
    assert (
        cfg.train.datasets.synthetic_us.preprocessing.crop_foreground.enabled is True
    )
    assert cfg.train.datasets.synthetic_us.preprocessing.crop_foreground.margin == 0
    assert synthetic_pipeline is not synthetic_us_pipeline
    assert synthetic_pipeline.train_aug.adjust_contrast.prob == 0.0
    assert synthetic_us_pipeline.train_aug.adjust_contrast.prob == 0.0


def test_train_config_only_exposes_spacing_aware_source_batching(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    assert "batch_size" not in cfg.train.train_loader_kwargs
    assert "fill_mode" not in cfg.train.datasets.synthetic.data_pipeline.patching
    assert "refill" not in cfg.train.datasets.synthetic.data_pipeline.patching


def test_train_dataloader_uses_variable_spacing_batch_sampler(monkeypatch):
    class TrainDataset:
        def __len__(self):
            return 8

        def __getitem__(self, request):
            return {
                "index": request.index,
                "spacing": torch.as_tensor(request.spacing),
            }

        def get_collate_fn(self):
            return default_collate

    class ValDataset:
        def __len__(self):
            return 8

        def __getitem__(self, request):
            return {
                "index": request.index,
                "spacing": torch.as_tensor(request.spacing),
            }

        def get_collate_fn(self):
            return default_collate

    monkeypatch.setattr("train_discriminator.reset_cache", lambda data_cfg: None)
    monkeypatch.setattr(
        "train_discriminator.get_train_ds",
        lambda train_cfg, data_cfg, seed, split: TrainDataset(),
    )
    monkeypatch.setattr(
        "train_discriminator.get_val_ds",
        lambda train_cfg, data_cfg, seed, split: ValDataset(),
    )
    monkeypatch.setattr(
        "train_discriminator.get_sampling_geometries",
        lambda data_cfg, seed, split: [
            [
                {
                    "spatial_size": [16, 16, 16],
                    "affine": torch.eye(4).tolist(),
                }
            ]
            for _ in range(8)
        ],
    )
    cfg = OmegaConf.create(
        {
            "seed": 3,
            "train": {
                "validation_data": {},
                "datasets": {
                    "synthetic": {"name": "synthetic"},
                    "synthetic_us": {"name": "synthetic-mri-us"},
                },
                "dataset_batches_per_step": {
                    "synthetic": 1,
                    "synthetic_us": 1,
                },
                "micro_batch_size": 4,
                "val_micro_batch_size": 4,
                "val_patches_per_volume": 2,
                "train_loader_kwargs": {
                    "num_workers": 0,
                    "pin_memory": False,
                    "persistent_workers": False,
                },
                "val_loader_kwargs": {
                    "num_workers": 0,
                    "pin_memory": False,
                    "persistent_workers": False,
                },
                "data_pipeline": {
                    "patch_size": [8, 8, 8],
                    "patching": {
                        "count": 2,
                    },
                    "spacing": {
                        "train": {
                            "mode": "const",
                            "const": {"pixdim": [1.0, 1.0, 1.0]},
                            "disc": {
                                "pixdims": [[1.0, 1.0, 1.0]],
                            },
                            "cont": {
                                "pixdim_min": [1.0, 1.0, 1.0],
                                "pixdim_max": [1.0, 1.0, 1.0],
                                "isotropic": True,
                                "distribution": "uniform",
                            },
                        },
                        "val": {
                            "pixdim_min": [1.0, 1.0, 1.0],
                            "pixdim_max": [2.0, 2.0, 2.0],
                            "num_spacings": 2,
                        },
                    },
                },
            },
        }
    )
    shared_pipeline = cfg.train.data_pipeline
    cfg.train.validation_data.data_pipeline = OmegaConf.create(
        OmegaConf.to_container(shared_pipeline, resolve=True)
    )
    for data_cfg in cfg.train.datasets.values():
        data_cfg.data_pipeline = OmegaConf.create(
            OmegaConf.to_container(shared_pipeline, resolve=True)
        )
    cfg.train.datasets.synthetic_us.data_pipeline.spacing.train.const.pixdim = [
        0.5,
        0.5,
        0.5,
    ]
    del cfg.train.data_pipeline

    train_loader, val_loader = _get_dataloaders(cfg)
    train_iterator = iter(train_loader)
    synthetic_batch = next(train_iterator)
    synthetic_us_batch = next(train_iterator)

    assert isinstance(train_loader, MultiDatasetTrainLoader)
    assert set(train_loader.loaders) == {"synthetic", "synthetic_us"}
    assert (
        train_loader.loaders["synthetic"]
        is not train_loader.loaders["synthetic_us"]
    )
    assert train_loader.loaders["synthetic"].num_workers == 0
    assert train_loader.loaders["synthetic_us"].num_workers == 0
    synthetic_loader = train_loader.loaders["synthetic"]
    assert isinstance(synthetic_loader.batch_sampler, SpacingAwareBatchSampler)
    assert synthetic_batch["index"].shape == (2,)
    assert torch.equal(synthetic_batch["spacing"], torch.ones(2, 3))
    assert synthetic_batch["dataset_name"] == "synthetic"
    assert synthetic_us_batch["dataset_name"] == "synthetic_us"
    assert torch.equal(
        synthetic_us_batch["spacing"],
        torch.full((2, 3), 0.5),
    )
    assert isinstance(val_loader.batch_sampler, SpacingAwareBatchSampler)
    assert val_loader.batch_sampler.spacing_schedule == "round_robin"
    assert val_loader.batch_sampler.target_patch_count == 4


@pytest.mark.parametrize(
    ("ablation", "disabled_augmentation", "spacing_mode"),
    [
        ("baseline", None, "cont"),
        ("no_smoothing", "gaussian_smooth", "cont"),
        ("no_noise", "gaussian_noise", "cont"),
        ("no_bias_field", "bias_field", "cont"),
        ("no_contrast", "adjust_contrast", "cont"),
        ("no_affine", "affine", "cont"),
        ("original_spacing", None, "original"),
    ],
)
def test_train_augmentation_ablations_disable_one_augmentation(
    ablation,
    disabled_augmentation,
    spacing_mode,
):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/train_aug={ablation}",
            ],
        )
    OmegaConf.resolve(cfg)

    expected_probabilities = {
        "gaussian_smooth": 0.5,
        "gaussian_noise": 0.5,
        "bias_field": 0.5,
        "adjust_contrast": 0.0,
        "affine": 0.5,
    }
    if disabled_augmentation is not None:
        expected_probabilities[disabled_augmentation] = 0.0

    for data_cfg in cfg.train.datasets.values():
        for augmentation, expected_probability in expected_probabilities.items():
            assert data_cfg.data_pipeline.train_aug[augmentation].prob == (
                expected_probability
            )
        assert data_cfg.data_pipeline.spacing.train.mode == spacing_mode


def test_original_spacing_ablation_keeps_shared_loader_and_backend():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "+ablations/train_aug=original_spacing",
            ],
        )
    OmegaConf.resolve(cfg)

    assert cfg.train.validation_data.backend.resolve_io == "full"
    assert cfg.train.train_loader_kwargs.num_workers == 16
    assert "prefetch_factor" not in cfg.train.train_loader_kwargs


@pytest.mark.parametrize(
    ("ablation", "disabled_augmentations"),
    [
        ("no_contrast_no_noise", {"adjust_contrast", "gaussian_noise"}),
        ("no_noise_no_affine", {"gaussian_noise", "affine"}),
        ("no_contrast_no_affine", {"adjust_contrast", "affine"}),
        (
            "no_contrast_no_noise_no_affine",
            {"adjust_contrast", "gaussian_noise", "affine"},
        ),
    ],
)
def test_combined_train_augmentation_ablations_compose(
    ablation,
    disabled_augmentations,
):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/train_aug={ablation}",
            ],
        )
    OmegaConf.resolve(cfg)

    base_probabilities = {
        "adjust_contrast": 0.0,
        "gaussian_noise": 0.5,
        "affine": 0.5,
    }
    for augmentation, base_probability in base_probabilities.items():
        expected_probability = (
            0.0 if augmentation in disabled_augmentations else base_probability
        )
        for data_cfg in cfg.train.datasets.values():
            assert data_cfg.data_pipeline.train_aug[augmentation].prob == (
                expected_probability
            )


@pytest.mark.parametrize(
    "ablation",
    [
        "log_uniform_0p75_5",
        "uniform_0p75_5",
        "uniform_0p75_3",
        "uniform_1p5_5",
        "uniform_1p5_3",
        "constant_2",
    ],
)
def test_spacing_ablations_inherit_no_contrast_and_no_extensive_validation(
    ablation,
):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/train_spacing={ablation}",
            ],
        )
    OmegaConf.resolve(cfg)

    assert all(
        data_cfg.data_pipeline.train_aug.adjust_contrast.prob == 0.0
        for data_cfg in cfg.train.datasets.values()
    )
    assert cfg.train.extensive_validation.registration.enabled is False
    assert cfg.train.extensive_validation.controlled_deformation.enabled is False


@pytest.mark.parametrize(
    ("ablation", "config_path", "expected"),
    [
        (
            "weak_contrast",
            "train.datasets.synthetic.data_pipeline.train_aug.adjust_contrast.gamma",
            [0.75, 1.3333333333333333],
        ),
        (
            "weak_smoothing",
            "train.datasets.synthetic.data_pipeline.train_aug.gaussian_smooth.sigma_x",
            [0.25, 1.0],
        ),
        (
            "constant_spacing_2mm",
            "train.datasets.synthetic.data_pipeline.spacing.train.mode",
            "const",
        ),
    ],
)
def test_followup_train_augmentation_strength_ablations(
    ablation,
    config_path,
    expected,
):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/train_aug={ablation}",
            ],
        )
    OmegaConf.resolve(cfg)

    assert OmegaConf.select(cfg, config_path) == expected
    if ablation == "weak_smoothing":
        smooth_cfg = cfg.train.datasets.synthetic.data_pipeline.train_aug.gaussian_smooth
        assert smooth_cfg.sigma_y == expected
        assert smooth_cfg.sigma_z == expected
    if ablation == "constant_spacing_2mm":
        assert cfg.train.datasets.synthetic.data_pipeline.spacing.train.const.pixdim == [2.0, 2.0, 2.0]


def test_batch_visualizations_log_the_first_fixed_batch_counts():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=["run.name=test"],
        )
    OmegaConf.resolve(cfg)

    assert cfg.local_logging.batch_viz.enabled
    assert cfg.train.batch_viz.train_batches == 20
    assert cfg.train.batch_viz.val_batches == 5


def test_default_config_has_one_fixed_siglip_training_path():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    assert "loss" not in cfg.train
    assert all(
        "grouping" not in data_cfg.data_pipeline
        for data_cfg in cfg.train.datasets.values()
    )
    assert cfg.train.micro_batch_size == 32
    assert cfg.train.val_micro_batch_size == 16
    assert cfg.train.dataset_batches_per_step == {
        "synthetic": 2,
        "synthetic_us": 2,
    }
    trainer_kwargs = _get_trainer_kwargs(cfg)
    assert trainer_kwargs["accumulate_grad_batches"] == 4
    assert (
        cfg.train.micro_batch_size * trainer_kwargs["accumulate_grad_batches"]
        == 128
    )
    assert "batch_size" not in cfg.train.train_loader_kwargs
    assert all(
        data_cfg.data_pipeline.patch_size == [33, 33, 33]
        for data_cfg in cfg.train.datasets.values()
    )


def test_synthetic_us_config_exposes_variant_modality_subsets():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@train.validation_data=synthetic-mri-us",
            ],
        )
    OmegaConf.resolve(cfg)

    assert cfg.train.validation_data.name == "synthetic-mri-us"
    assert cfg.train.validation_data.root_dir == "ds/synthetic_us/synthetic_mri-us"
    assert cfg.train.validation_data.sample_variants.enabled is True
    sampling = cfg.train.validation_data.modality_sampling
    us_modalities = ["us_0p3", "us_0p5", "us_0p7", "us_1p0"]
    assert sampling.cross_variant_probability == 0.0
    assert sampling.single_variant.c1 == ["flair", "t1", "t2"]
    assert sampling.single_variant.c2 == us_modalities
    assert sampling.cross_variant.c1 == us_modalities
    assert sampling.cross_variant.c2 == us_modalities
    assert cfg.train.validation_data.metadata.file == (
        "ds/synthetic_us/synthetic_us_85-5-10.json"
    )
    assert (
        cfg.train.validation_data.preprocessing.foreground_mask.source_key == "us_0p3"
    )
    assert cfg.train.validation_data.preprocessing.crop_foreground.enabled is True
    assert cfg.train.validation_data.preprocessing.crop_foreground.margin == 0
    assert cfg.train.validation_data.materialization.extra_keys == ["foreground_mask"]
    modalities = {
        modality.name: modality for modality in cfg.train.validation_data.modalities
    }
    assert "segmentations" not in modalities


def test_synthetic_us_us_config_exposes_cross_variant_sampling():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@train.validation_data=synthetic-mri-us-and-us-us",
            ],
        )
    OmegaConf.resolve(cfg)

    data_cfg = cfg.train.validation_data
    us_modalities = ["us_0p3", "us_0p5", "us_0p7", "us_1p0"]
    assert data_cfg.name == "synthetic-mri-us-and-us-us"
    assert data_cfg.root_dir == "ds/synthetic_us/synthetic_us-us"
    assert data_cfg.sample_variants.enabled is True
    assert data_cfg.modality_sampling.cross_variant_probability == 0.5
    assert data_cfg.modality_sampling.single_variant.c1 == ["flair", "t1", "t2"]
    assert data_cfg.modality_sampling.single_variant.c2 == us_modalities
    assert data_cfg.modality_sampling.cross_variant.c1 == us_modalities
    assert data_cfg.modality_sampling.cross_variant.c2 == us_modalities
    assert data_cfg.metadata.file == (
        "ds/synthetic_us/synthetic_us_us_85-5-10.json"
    )
    assert data_cfg.cache.dir.endswith("/cache/synthetic_us_us")
    assert data_cfg.preprocessing.crop_foreground.enabled is True
    assert data_cfg.preprocessing.crop_foreground.margin == 0
    assert (
        data_cfg.preprocessing.crop_foreground.mode == "variant_intersection"
    )
    assert re.fullmatch(
        data_cfg.sample_regex_pattern,
        "UPENN-GBM-00001_11/data_mri/"
        "00001-11-Case013-FLAIR-T2_FLAIR.nii.gz",
    )


@pytest.mark.parametrize(
    ("data_name", "source_modalities", "c1_modalities", "c2_modalities"),
    [
        ("synthetic", ["c1", "c2", "segmentations"], ["c1"], ["c2"]),
        ("upenn-gbm", ["t1", "t2", "brain_mask"], ["t1"], ["t2"]),
        (
            "remind",
            ["mri-cet1", "mri-t2", "mri-flair", "target", "us"],
            ["mri-cet1"],
            ["us"],
        ),
    ],
)
def test_dataset_configs_map_named_modalities_to_c1_and_c2(
    data_name,
    source_modalities,
    c1_modalities,
    c2_modalities,
):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"data@train.validation_data={data_name}",
            ],
        )
    OmegaConf.resolve(cfg)

    assert [
        modality.name for modality in cfg.train.validation_data.modalities
    ] == source_modalities
    assert all(
        "enabled" not in modality
        for modality in cfg.train.validation_data.modalities
    )
    assert cfg.train.validation_data.modality_sampling.c1 == c1_modalities
    assert cfg.train.validation_data.modality_sampling.c2 == c2_modalities


@pytest.mark.parametrize(
    (
        "ablation",
        "embedding_dim",
        "optimizer_type",
        "weight_decay",
        "scheduler_type",
    ),
    [
        ("baseline", 128, "adam", 1e-5, "cosine_annealing"),
        ("embedding_dim128", 128, "adam", 1e-5, "cosine_annealing"),
        ("cosine_decay", 128, "adam", 1e-5, "cosine_annealing"),
        (
            "adamw_weight_decay_0p1",
            128,
            "adamw",
            0.1,
            "cosine_annealing",
        ),
    ],
)
def test_training_rough_idea_ablations_compose_with_current_defaults(
    ablation,
    embedding_dim,
    optimizer_type,
    weight_decay,
    scheduler_type,
):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/training_rough_ideas={ablation}",
                "train.trainer_kwargs.max_steps=100000",
            ],
        )
    OmegaConf.resolve(cfg)

    assert cfg.discriminator.embedding_dim == embedding_dim
    assert "encoder" not in cfg.discriminator
    assert cfg.train.optimizer.type == optimizer_type
    assert cfg.train.optimizer.kwargs.lr == pytest.approx(1e-4)
    assert cfg.train.optimizer.kwargs.weight_decay == pytest.approx(weight_decay)
    assert cfg.train.lr_scheduler.type == scheduler_type
    assert cfg.train.lr_scheduler.interval == "step"
    assert cfg.train.lr_scheduler.frequency == 1
    assert cfg.train.lr_scheduler.kwargs.T_max == 100000
    assert cfg.train.lr_scheduler.kwargs.eta_min == pytest.approx(1e-6)
    assert cfg.train.extensive_validation.registration.dataset.n_samples == 10


@pytest.mark.parametrize(
    ("dataset_ablation", "data_name"),
    [
        ("synthetic", "synthetic"),
        ("synthetic_mri_us", "synthetic-mri-us"),
        (
            "synthetic_mri_us_and_us_us",
            "synthetic-mri-us-and-us-us",
        ),
    ],
)
def test_training_dataset_ablation_pairs_validation_and_registration_data(
    dataset_ablation,
    data_name,
):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/training_dataset={dataset_ablation}",
            ],
        )
    OmegaConf.resolve(cfg)

    assert cfg.train.validation_data.name == data_name
    active_dataset_names = [
        dataset_name
        for dataset_name, count in cfg.train.dataset_batches_per_step.items()
        if count > 0
    ]
    assert len(active_dataset_names) == 1
    assert cfg.train.datasets[active_dataset_names[0]].name == data_name
    extensive_cfg = cfg.train.extensive_validation
    assert extensive_cfg.registration.data.name == data_name
    assert extensive_cfg.registration.dataset.split == "val"
    assert extensive_cfg.controlled_deformation.data.name == data_name
    assert extensive_cfg.controlled_deformation.dataset.split == "val"


def test_combined_training_dataset_ablation_uses_both_datasets():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "+ablations/training_dataset=combined",
            ],
        )
    OmegaConf.resolve(cfg)

    assert cfg.train.validation_data.name == "synthetic"
    assert cfg.train.validation_data.splits == {
        "train": 0.85,
        "val": 0.05,
        "test": 0.10,
    }
    assert cfg.train.datasets.synthetic.name == "synthetic"
    assert (
        cfg.train.datasets.synthetic_us.name
        == "synthetic-mri-us-and-us-us"
    )
    assert (
        cfg.train.datasets.synthetic_us.modality_sampling.cross_variant_probability
        == 0.5
    )
    assert cfg.train.dataset_batches_per_step == {
        "synthetic": 2,
        "synthetic_us": 2,
    }
    extensive_cfg = cfg.train.extensive_validation
    assert extensive_cfg.registration.data.name == "synthetic"
    assert extensive_cfg.controlled_deformation.data.name == "synthetic"


def test_pretrained_combined_ablation_loads_only_model_weights():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "+ablations/training_dataset=combined_synthetic_pretrained",
            ],
        )
    OmegaConf.resolve(cfg)

    assert cfg.discriminator.embedding_dim == 128
    assert cfg.train.micro_batch_size == 32
    assert cfg.train.mixup.enabled is False
    assert cfg.train.dataset_batches_per_step == {
        "synthetic": 2,
        "synthetic_us": 2,
    }
    assert cfg.train.modality_gradients.stop_modalities == ["flair", "t1", "t2"]
    alignment_cfg = cfg.train.aux_loss.pretrained_embedding_alignment
    assert alignment_cfg.enabled is True
    assert alignment_cfg.measure_cosine_similarity is False
    assert alignment_cfg.modalities == [
        "flair",
        "t1",
        "t2",
    ]
    assert alignment_cfg.weight == pytest.approx(1.0)
    assert cfg.train.resume.enabled is True
    assert cfg.train.resume.model_weights_only is True
    assert cfg.train.resume.wandb_run_id is None
    assert cfg.train.resume.reinit_earlystopping is False
    assert cfg.train.resume.ckpt_path.endswith(
        "/20260820_233456_fullyconv_siglip_100k/"
        "0_20260820_233456_fullyconv_siglip_100k/"
        "checkpoints/last-100000.ckpt"
    )


@pytest.mark.parametrize(
    ("ablation", "alignment_enabled"),
    [
        ("dim128_mixed_mri_us_100k_full_backprop_with_aux", True),
        ("dim128_mixed_mri_us_100k_stopped_backprop_no_aux", False),
    ],
)
def test_anchored_ablations_measure_cosine_without_changing_auxiliary_loss(
    ablation,
    alignment_enabled,
):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/anchored_training={ablation}",
            ],
        )
    OmegaConf.resolve(cfg)

    alignment_cfg = cfg.train.aux_loss.pretrained_embedding_alignment
    assert alignment_cfg.enabled is alignment_enabled
    assert alignment_cfg.measure_cosine_similarity is True
    assert alignment_cfg.modalities == ["c1", "c2", "flair", "t1", "t2"]


def _make_named_stateful_loader(dataset_name, length):
    return StatefulDataLoader(
        [
            {
                "value": torch.tensor(index),
                "source": dataset_name,
            }
            for index in range(length)
        ],
        batch_size=None,
        num_workers=0,
    )


def _make_multi_dataset_loader():
    return MultiDatasetTrainLoader(
        loaders={
            "synthetic": _make_named_stateful_loader("synthetic", 3),
            "synthetic_us": _make_named_stateful_loader("synthetic_us", 2),
        },
        dataset_batches_per_step={
            "synthetic": 2,
            "synthetic_us": 1,
        },
    )


def test_multi_dataset_loader_emits_dataset_pure_accumulation_groups():
    loader = _make_multi_dataset_loader()

    batches = list(loader)
    dataset_schedule = [batch["dataset_name"] for batch in batches]

    assert len(batches) % 3 == 0
    assert all(
        dataset_schedule[index : index + 3]
        == ["synthetic", "synthetic", "synthetic_us"]
        for index in range(0, len(dataset_schedule), 3)
    )
    assert all(batch["dataset_name"] == batch["source"] for batch in batches)


def test_multi_dataset_loader_restores_each_loader_and_schedule_position():
    loader = _make_multi_dataset_loader()
    iterator = iter(loader)
    next(iterator)
    next(iterator)
    next(iterator)
    next(iterator)
    state = loader.state_dict()
    expected = [
        (batch["dataset_name"], int(batch["value"]))
        for batch in iterator
    ]

    restored = _make_multi_dataset_loader()
    restored.load_state_dict(state)
    actual = [
        (batch["dataset_name"], int(batch["value"]))
        for batch in restored
    ]

    assert actual == expected


class _OptimizerStepRecorder(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.dataset_names = []

    def training_step(self, batch, batch_idx):
        self.dataset_names.append(batch["dataset_name"])
        return self.weight.square() * batch["value"].float()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def test_lightning_optimizer_steps_align_with_complete_dataset_schedule():
    loader = MultiDatasetTrainLoader(
        loaders={
            "synthetic": _make_named_stateful_loader("synthetic", 8),
            "synthetic_us": _make_named_stateful_loader("synthetic_us", 8),
        },
        dataset_batches_per_step={
            "synthetic": 2,
            "synthetic_us": 1,
        },
    )
    model = _OptimizerStepRecorder()
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=2,
        accumulate_grad_batches=3,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    trainer.fit(model, train_dataloaders=loader)

    assert trainer.global_step == 2
    assert model.dataset_names == [
        "synthetic",
        "synthetic",
        "synthetic_us",
        "synthetic",
        "synthetic",
        "synthetic_us",
    ]


def test_extensive_validation_checkpoint_is_not_a_model_checkpoint_callback(tmp_path):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    callbacks = _get_callbacks(cfg, tmp_path)
    assert "extensive-validation-{step}" not in {
        getattr(callback, "filename", None) for callback in callbacks
    }


def test_extensive_validation_schedule_includes_80k(tmp_path):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "train.extensive_validation.start_step=80000",
                "train.extensive_validation.every_n_train_steps=2000",
            ],
        )
    OmegaConf.resolve(cfg)

    scheduled_steps = list(
        range(
            cfg.train.extensive_validation.start_step,
            cfg.train.trainer_kwargs.max_steps + 1,
            cfg.train.extensive_validation.every_n_train_steps,
        )
    )
    assert scheduled_steps == [
        80000,
        82000,
        84000,
        86000,
        88000,
        90000,
        92000,
        94000,
        96000,
        98000,
        100000,
    ]

def test_controlled_deformation_fraction_checkpoints_are_independent(tmp_path):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    cfg.train.extensive_validation.registration.enabled = True
    cfg.train.extensive_validation.controlled_deformation.enabled = True
    callbacks = _get_callbacks(cfg, tmp_path)
    monitors = {
        callback.monitor
        for callback in callbacks
        if getattr(callback, "monitor", None) is not None
    }

    assert {
        "val/controlled_deformation_translation_fraction_monotonically_increasing",
        "val/controlled_deformation_rotation_fraction_monotonically_increasing",
        "val/controlled_deformation_nonlinear_fraction_monotonically_increasing",
        "val/controlled_deformation_nonlinear_single_fraction_monotonically_increasing",
    }.issubset(monitors)

    cfg.train.extensive_validation.registration.enabled = False
    cfg.train.extensive_validation.controlled_deformation.enabled = False
    disabled_monitors = {
        callback.monitor
        for callback in _get_callbacks(cfg, tmp_path)
        if getattr(callback, "monitor", None) is not None
    }
    assert "val/registration_tre_mean_mm" not in disabled_monitors
    assert not {
        "val/controlled_deformation_translation_fraction_monotonically_increasing",
        "val/controlled_deformation_rotation_fraction_monotonically_increasing",
        "val/controlled_deformation_nonlinear_fraction_monotonically_increasing",
        "val/controlled_deformation_nonlinear_single_fraction_monotonically_increasing",
    } & disabled_monitors


@pytest.mark.parametrize("receptive_field", [9, 17, 33, 65])
def test_receptive_field_training_configs(receptive_field):
    OmegaConf.register_new_resolver("oc.eval", eval, replace=True)
    config_dir = Path(__file__).resolve().parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/receptive_field=rf{receptive_field}",
            ],
        )
    OmegaConf.resolve(cfg)
    model = _get_model(cfg)
    assert model.discriminator.receptive_field == receptive_field
    assert cfg.train.micro_batch_size == 32
    assert dict(cfg.train.dataset_batches_per_step) == {"synthetic": 2, "synthetic_us": 2}
    assert not cfg.train.resume.enabled
    assert not cfg.train.aux_loss.pretrained_embedding_alignment.enabled
    assert not cfg.train.aux_loss.pretrained_embedding_alignment.measure_cosine_similarity
    for data_cfg in [*cfg.train.datasets.values(), cfg.train.validation_data]:
        assert list(data_cfg.data_pipeline.patch_size) == [receptive_field] * 3
        assert data_cfg.data_pipeline.patching.count == 16
        assert list(data_cfg.data_pipeline.train_aug.affine.translate_range) == [5.0] * 3

    for pipeline in [
        cfg.train.datasets.synthetic.data_pipeline,
        cfg.train.datasets.synthetic_us.data_pipeline,
        cfg.train.validation_data.data_pipeline,
    ]:
        pipeline.patch_size[0] = receptive_field + 1
        with pytest.raises(AssertionError, match="must equal the model receptive field"):
            _validate_training_patch_sizes(cfg.train, receptive_field)
        pipeline.patch_size[0] = receptive_field



@pytest.mark.parametrize("receptive_field", [9, 17, 33, 65])
def test_infonce_composes_for_all_fully_convolutional_models(receptive_field):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=[
            "run.name=test_infonce",
            f"discriminator=fully_convolutional_rf{receptive_field}",
            "discriminator.loss=infonce",
            "train.mixup.enabled=false",
        ])
    OmegaConf.resolve(cfg)
    assert cfg.discriminator.loss == "infonce"
    assert cfg.train.checkpoint.kwargs_list[1].monitor == "val/infonce_loss"
    assert "val/infonce_loss" in cfg.train.checkpoint.kwargs_list[1].filename
    assert cfg.train.early_stopping.kwargs.monitor == "val/infonce_loss"
    assert cfg.discriminator.siglip_temp.learnable
    model = FullyConvolutional3DSigLIP(
        embedding_dim=cfg.discriminator.embedding_dim,
        n_negatives_per_positive=cfg.train.micro_batch_size - 1,
        siglip_temp_init=cfg.discriminator.siglip_temp.init,
        siglip_temp_learnable=cfg.discriminator.siglip_temp.learnable,
        siglip_bias_init=cfg.discriminator.siglip_bias.init,
        siglip_bias_learnable=cfg.discriminator.siglip_bias.learnable,
        blocks_per_stage=cfg.discriminator.blocks_per_stage,
        stage_channels=cfg.discriminator.stage_channels,
        kernel_sizes=cfg.discriminator.kernel_sizes,
        pointwise_second_block=cfg.discriminator.pointwise_second_block,
        loss=cfg.discriminator.loss,
    )
    assert model.receptive_field == receptive_field
    assert model.siglip_bias is None
