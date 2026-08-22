import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning.fabric.plugins.io import TorchCheckpointIO
from omegaconf import OmegaConf
from torch.utils.data import default_collate

from data.batch_transform import SpacingBatchIndex
from train.spacing_batch_sampler import SpacingAwareBatchSampler
from train_discriminator import _get_callbacks, _get_checkpoint, _get_dataloaders


def test_full_training_checkpoint_loads_spacing_batch_indices(tmp_path):
    checkpoint_path = tmp_path / "hpc.ckpt"
    checkpoint_io = TorchCheckpointIO()
    checkpoint_io.save_checkpoint(
        {
            "global_step": 1000,
            "batch_index": SpacingBatchIndex(
                index=3,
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
        spacing=(1.0, 2.0, 3.0),
    )


def test_get_checkpoint_prefers_latest_lightning_hpc_checkpoint(tmp_path):
    original_checkpoint = tmp_path / "original.ckpt"
    original_checkpoint.touch()
    (tmp_path / "hpc_ckpt_2.ckpt").touch()
    expected_checkpoint = tmp_path / "hpc_ckpt_10.ckpt"
    expected_checkpoint.touch()
    (tmp_path / "hpc_ckpt_invalid.ckpt").touch()
    cfg = SimpleNamespace(
        train=SimpleNamespace(
            resume=SimpleNamespace(
                enabled=True,
                ckpt_path=str(original_checkpoint),
                reinit_earlystopping=False,
            )
        )
    )

    assert _get_checkpoint(cfg, tmp_path) == str(expected_checkpoint)


def test_get_checkpoint_uses_configured_resume_without_hpc_checkpoint(tmp_path):
    original_checkpoint = tmp_path / "original.ckpt"
    cfg = SimpleNamespace(
        train=SimpleNamespace(
            resume=SimpleNamespace(
                enabled=True,
                ckpt_path=str(original_checkpoint),
                reinit_earlystopping=False,
            )
        )
    )

    assert _get_checkpoint(cfg, tmp_path) == str(original_checkpoint)


def test_default_config_resolves_validation_sampling_and_schedule():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    assert cfg.train.val_micro_batch_size == 16
    assert cfg.train.val_micro_batch_size % cfg.train.val_patches_per_volume == 0
    assert cfg.train.data_pipeline.spacing.val.pixdim_min == [1.5, 1.5, 1.5]
    assert cfg.train.data_pipeline.spacing.val.pixdim_max == [3.0, 3.0, 3.0]
    assert cfg.train.data_pipeline.spacing.val.num_spacings == 3
    assert cfg.train.val_patches_per_volume == 8
    assert "batch_size" not in cfg.train.val_loader_kwargs
    assert "drop_last" not in cfg.train.val_loader_kwargs
    assert cfg.train.num_validation_epochs == 50
    assert cfg.train.trainer_kwargs.max_steps == 100000
    assert cfg.train.trainer_kwargs.val_check_interval == (
        cfg.train.checkpoint.every_n_train_steps
        * cfg.train.trainer_kwargs.accumulate_grad_batches
    )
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
    assert registration_cfg.metric.name == "deepmi"
    assert set(registration_cfg.metric) == {
        "name",
        "stride",
        "cost_volume",
        "inference_dtype",
    }
    assert registration_cfg.metric.stride == 1
    assert registration_cfg.solver.name == "multires_svf"
    assert registration_cfg.visualization.max_samples == 10
    assert registration_cfg.visualization.step_indices == [79, 159, 239, 279, 319, 359]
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
    masking_cfg = cfg.train.data_pipeline.train_aug.masking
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
                "train.effective_train_batch_size=32",
            ],
        )
    OmegaConf.resolve(default_cfg)
    OmegaConf.resolve(smaller_microbatch_cfg)

    assert default_cfg.discriminator.siglip_bias.init == pytest.approx(-math.log(31))
    assert smaller_microbatch_cfg.discriminator.siglip_bias.init == pytest.approx(
        -math.log(7)
    )


def test_default_config_uses_uniform_1p5_3_spacing_without_contrast():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    spacing_cfg = cfg.train.data_pipeline.spacing.train
    assert spacing_cfg.mode == "cont"
    assert spacing_cfg.cont.pixdim_min == [1.5, 1.5, 1.5]
    assert spacing_cfg.cont.pixdim_max == [3.0, 3.0, 3.0]
    assert spacing_cfg.cont.distribution == "uniform"
    assert cfg.train.data_pipeline.spacing.val.pixdim_min == [1.5, 1.5, 1.5]
    assert cfg.train.data_pipeline.spacing.val.pixdim_max == [3.0, 3.0, 3.0]
    assert cfg.train.data_pipeline.spacing.val.num_spacings == 3
    assert cfg.train.data_pipeline.train_aug.adjust_contrast.prob == 0.0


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
    assert "fill_mode" not in cfg.train.data_pipeline.patching
    assert "refill" not in cfg.train.data_pipeline.patching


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
        lambda train_cfg, seed, split: TrainDataset(),
    )
    monkeypatch.setattr(
        "train_discriminator.get_val_ds",
        lambda train_cfg, seed, split: ValDataset(),
    )
    monkeypatch.setattr(
        "train_discriminator.get_sampling_geometries",
        lambda data_cfg, seed, split: [
            {
                "spatial_size": [16, 16, 16],
                "affine": torch.eye(4).tolist(),
            }
            for _ in range(8)
        ],
    )
    cfg = OmegaConf.create(
        {
            "seed": 3,
            "train": {
                "data": {},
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

    train_loader, val_loader = _get_dataloaders(cfg)
    batch = next(iter(train_loader))

    assert isinstance(train_loader.batch_sampler, SpacingAwareBatchSampler)
    assert batch["index"].shape == (2,)
    assert torch.equal(batch["spacing"], torch.ones(2, 3))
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

    for augmentation, expected_probability in expected_probabilities.items():
        assert cfg.train.data_pipeline.train_aug[augmentation].prob == (
            expected_probability
        )
    assert cfg.train.data_pipeline.spacing.train.mode == spacing_mode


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

    assert cfg.train.data.backend.resolve_io == "full"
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
        assert (
            cfg.train.data_pipeline.train_aug[augmentation].prob
            == expected_probability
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

    assert cfg.train.data_pipeline.train_aug.adjust_contrast.prob == 0.0
    assert cfg.train.extensive_validation.registration.enabled is False
    assert cfg.train.extensive_validation.controlled_deformation.enabled is False


@pytest.mark.parametrize(
    ("ablation", "config_path", "expected"),
    [
        (
            "weak_contrast",
            "train.data_pipeline.train_aug.adjust_contrast.gamma",
            [0.75, 1.3333333333333333],
        ),
        (
            "weak_smoothing",
            "train.data_pipeline.train_aug.gaussian_smooth.sigma_x",
            [0.25, 1.0],
        ),
        (
            "constant_spacing_2mm",
            "train.data_pipeline.spacing.train.mode",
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
        smooth_cfg = cfg.train.data_pipeline.train_aug.gaussian_smooth
        assert smooth_cfg.sigma_y == expected
        assert smooth_cfg.sigma_z == expected
    if ablation == "constant_spacing_2mm":
        assert cfg.train.data_pipeline.spacing.train.const.pixdim == [2.0, 2.0, 2.0]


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
    assert "grouping" not in cfg.train.data_pipeline
    assert "neg_construction" not in cfg.train.data_pipeline
    assert cfg.train.micro_batch_size == 32
    assert cfg.train.val_micro_batch_size == 16
    assert cfg.train.effective_train_batch_size == 128
    assert cfg.train.trainer_kwargs.accumulate_grad_batches == 4
    assert "batch_size" not in cfg.train.train_loader_kwargs
    assert cfg.train.data_pipeline.patch_size == [33, 33, 33]


def test_cate_mri_us_config_exposes_variant_modality_subsets():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=["run.name=test", "data@train.data=cate-mri-us"],
        )
    OmegaConf.resolve(cfg)

    assert cfg.train.data.name == "cate-mri-us"
    assert cfg.train.data.root_dir == "ds/synthetic_us/synthetic_mri-us"
    assert cfg.train.data.sample_variants.enabled is True
    assert cfg.train.data.modality_sampling.c1 == ["flair", "t1", "t2"]
    assert cfg.train.data.modality_sampling.c2 == [
        "us_0p3",
        "us_0p5",
        "us_0p7",
        "us_1p0",
    ]
    assert cfg.train.data.metadata.file == "ds/synthetic_us/cate_mri_us.json"
    assert cfg.train.data.preprocessing.foreground_mask.source_key == "us_0p3"
    assert cfg.train.data.materialization.extra_keys == ["foreground_mask"]
    modalities = {modality.name: modality for modality in cfg.train.data.modalities}
    assert "segmentations" not in modalities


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
            overrides=["run.name=test", f"data@train.data={data_name}"],
        )
    OmegaConf.resolve(cfg)

    assert [modality.name for modality in cfg.train.data.modalities] == source_modalities
    assert all("enabled" not in modality for modality in cfg.train.data.modalities)
    assert cfg.train.data.modality_sampling.c1 == c1_modalities
    assert cfg.train.data.modality_sampling.c2 == c2_modalities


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
                "+ablations/deformation_augmentation_joint=no_deformation",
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
    assert cfg.train.data_pipeline.deformation_augmentation_joint.affine.enabled is False
    assert (
        cfg.train.data_pipeline.deformation_augmentation_joint.non_linear.enabled
        is False
    )
    assert cfg.train.extensive_validation.registration.dataset.n_samples == 10


def test_deformed_negative_pair_defaults_target_local_nonlinear_deformations():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=["run.name=test"],
        )
    OmegaConf.resolve(cfg)

    negative_cfg = cfg.train.data_pipeline.deformed_negative_pairs
    positive_cfg = cfg.train.data_pipeline.deformation_augmentation_joint
    assert positive_cfg.affine.enabled is False
    assert positive_cfg.non_linear.enabled is False
    assert negative_cfg.n_copies_per_positive == 0
    assert negative_cfg.affine.enabled is True
    assert negative_cfg.non_linear.enabled is True
    assert negative_cfg.deform_schedule.sigma_min == 0.01
    assert negative_cfg.deform_schedule.sigma_max == 0.5
    assert negative_cfg.deform_schedule.shape == "log_uniform"
    assert "alpha" not in negative_cfg.deform_schedule
    assert "overlap_check" not in negative_cfg
    assert (
        negative_cfg.affine.rotation.sigma_multiplier
        == positive_cfg.affine.rotation.sigma_multiplier
    )
    assert (
        negative_cfg.affine.scaling.sigma_multiplier
        == positive_cfg.affine.scaling.sigma_multiplier
    )
    assert (
        negative_cfg.affine.shear.sigma_multiplier
        == positive_cfg.affine.shear.sigma_multiplier
    )
    assert (
        negative_cfg.affine.translation.sigma_multiplier
        == positive_cfg.affine.translation.sigma_multiplier
    )
    assert (
        negative_cfg.non_linear.sigma_multiplier
        > positive_cfg.non_linear.sigma_multiplier
    )


def test_affine_nonlinear_ablation_enables_joint_deformation():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "+ablations/deformation_augmentation_joint=affine_nonlinear",
            ],
        )
    OmegaConf.resolve(cfg)

    positive_cfg = cfg.train.data_pipeline.deformation_augmentation_joint
    assert positive_cfg.affine.enabled is True
    assert positive_cfg.non_linear.enabled is True


@pytest.mark.parametrize(
    ("dataset_ablation", "data_name"),
    [
        ("synthetic", "synthetic"),
        ("cate_mri_us", "cate-mri-us"),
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

    assert cfg.train.data.name == data_name
    extensive_cfg = cfg.train.extensive_validation
    assert extensive_cfg.registration.data.name == data_name
    assert extensive_cfg.registration.dataset.split == "val"
    assert extensive_cfg.controlled_deformation.data.name == data_name
    assert extensive_cfg.controlled_deformation.dataset.split == "val"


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
