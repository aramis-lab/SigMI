import logging
from typing import Literal

import monai.transforms as mT
import numpy as np
from omegaconf import OmegaConf

from data.dataset import get_persistent_dataset
from data.batch_transform import BatchTransformCompose, BatchTransformDataset
from train.data_transforms import (
    AddDeformedNegativeCopiesB,
    AddAllNegativeIndicesB,
    AdjacentPatchesB,
    AddDerangedNegativeIndicesB,
    FillPatchGroupsB,
    AddGroupIndexB,
    AddRandomNegativeIndicesB,
    RandAugmentedJointd,
    RandDeformedNegativePaird,
    RandomNonOverlappingPatchesB,
    OriginalSpacingB,
    SpacingB,
    FixedDiscreteSpacingGroupedB,
    RandomSpacingB,
    RandomSpacingGroupedB,
    RandomContinuousSpacingB,
    RandomContinuousSpacingGroupedB,
)
from train.ellipsoidal_masks import RandomEllipsoidalMaskingd

logger = logging.getLogger(__name__)


def _get_patch_transform(cfg, image_keys, count):
    patch_kwargs = {
        "keys": image_keys,
        "patch_size": OmegaConf.to_container(
            cfg.data_pipeline.patch_size, resolve=True
        ),
        "count": count,
        "lazy": True,
    }
    if cfg.data_pipeline.patching.strategy == "random_non_overlapping":
        return RandomNonOverlappingPatchesB(**patch_kwargs)
    if cfg.data_pipeline.patching.strategy == "adjacent":
        return AdjacentPatchesB(**patch_kwargs)
    raise ValueError(
        f"Unsupported patching strategy: {cfg.data_pipeline.patching.strategy}"
    )


def _get_negative_indices_transform(cfg):
    neg_construction_cfg = cfg.data_pipeline.neg_construction
    if neg_construction_cfg.mode == "random":
        return AddRandomNegativeIndicesB(
            key="neg_indices",
            n_negatives_per_positive=(
                neg_construction_cfg.random.n_negatives_per_positive
            ),
            group_key="group_idx",
        )
    if neg_construction_cfg.mode == "derange":
        return AddDerangedNegativeIndicesB(
            key="neg_indices",
            group_key="group_idx",
        )
    if neg_construction_cfg.mode == "all":
        return AddAllNegativeIndicesB(
            key="neg_indices",
            group_key="group_idx",
        )
    raise ValueError(
        f"Unsupported negative construction mode: {neg_construction_cfg.mode}"
    )


def _get_deformation_augmentation_transform(aug_cfg, image_keys):
    affine_cfg = aug_cfg.affine
    return RandAugmentedJointd(
        keys=image_keys,
        alpha=aug_cfg.deform_schedule.alpha,
        sigma_min=aug_cfg.deform_schedule.sigma_min,
        sigma_max=aug_cfg.deform_schedule.sigma_max,
        schedule=aug_cfg.deform_schedule.shape,
        affine_enabled=affine_cfg.enabled,
        rotation_enabled=affine_cfg.rotation.enabled,
        rotation_sigma_multiplier=affine_cfg.rotation.sigma_multiplier,
        scaling_enabled=affine_cfg.scaling.enabled,
        scaling_sigma_multiplier=affine_cfg.scaling.sigma_multiplier,
        shear_enabled=affine_cfg.shear.enabled,
        shear_sigma_multiplier=affine_cfg.shear.sigma_multiplier,
        translation_enabled=affine_cfg.translation.enabled,
        translation_sigma_multiplier=affine_cfg.translation.sigma_multiplier,
        non_linear_enabled=aug_cfg.non_linear.enabled,
        non_linear_sigma_multiplier=aug_cfg.non_linear.sigma_multiplier,
        control_grid_shape=OmegaConf.to_container(
            aug_cfg.non_linear.n_control_points,
            resolve=True,
        ),
        overlap_threshold=aug_cfg.overlap_check.threshold,
        overlap_grid_stride=aug_cfg.overlap_check.grid_stride,
        max_resample_attempts=aug_cfg.overlap_check.max_attempts,
        mode=aug_cfg.mode,
        padding_mode=aug_cfg.padding_mode,
        lazy=True,
    )


def _get_deformed_negative_transform(cfg, image_keys):
    aug_cfg = cfg.data_pipeline.deformed_negative_pairs
    affine_cfg = aug_cfg.affine
    return RandDeformedNegativePaird(
        keys=image_keys,
        sigma_min=aug_cfg.deform_schedule.sigma_min,
        sigma_max=aug_cfg.deform_schedule.sigma_max,
        schedule=aug_cfg.deform_schedule.shape,
        affine_enabled=affine_cfg.enabled,
        rotation_enabled=affine_cfg.rotation.enabled,
        rotation_sigma_multiplier=affine_cfg.rotation.sigma_multiplier,
        scaling_enabled=affine_cfg.scaling.enabled,
        scaling_sigma_multiplier=affine_cfg.scaling.sigma_multiplier,
        shear_enabled=affine_cfg.shear.enabled,
        shear_sigma_multiplier=affine_cfg.shear.sigma_multiplier,
        translation_enabled=affine_cfg.translation.enabled,
        translation_sigma_multiplier=affine_cfg.translation.sigma_multiplier,
        non_linear_enabled=aug_cfg.non_linear.enabled,
        non_linear_sigma_multiplier=aug_cfg.non_linear.sigma_multiplier,
        control_grid_shape=OmegaConf.to_container(
            aug_cfg.non_linear.n_control_points,
            resolve=True,
        ),
        mode=aug_cfg.mode,
        padding_mode=aug_cfg.padding_mode,
        lazy=True,
    )


def _get_train_spacing_transform(cfg, image_keys):
    spacing_cfg = cfg.data_pipeline.spacing.train
    padding_mode = cfg.data_pipeline.padding.resampling_mode
    if spacing_cfg.mode == "original":
        return OriginalSpacingB(
            keys=image_keys,
            spacing_key="spacing",
        )

    if spacing_cfg.mode == "const":
        return SpacingB(
            keys=image_keys,
            pixdim=OmegaConf.to_container(spacing_cfg.const.pixdim, resolve=True),
            spacing_key="spacing",
            padding_mode=padding_mode,
            lazy=True,
        )

    if spacing_cfg.mode == "disc":
        kwargs = {
            "keys": image_keys,
            "pixdim_choices": OmegaConf.to_container(
                spacing_cfg.disc.pixdims, resolve=True
            ),
            "spacing_key": "spacing",
            "padding_mode": padding_mode,
            "lazy": True,
        }
        if spacing_cfg.disc.group_equal:
            return RandomSpacingGroupedB(group_key="group_idx", **kwargs)
        return RandomSpacingB(**kwargs)

    if spacing_cfg.mode == "cont":
        kwargs = {
            "keys": image_keys,
            "pixdim_min": OmegaConf.to_container(
                spacing_cfg.cont.pixdim_min, resolve=True
            ),
            "pixdim_max": OmegaConf.to_container(
                spacing_cfg.cont.pixdim_max, resolve=True
            ),
            "isotropic": spacing_cfg.cont.isotropic,
            "distribution": spacing_cfg.cont.distribution,
            "spacing_key": "spacing",
            "padding_mode": padding_mode,
            "lazy": True,
        }
        if spacing_cfg.cont.group_equal:
            return RandomContinuousSpacingGroupedB(group_key="group_idx", **kwargs)
        return RandomContinuousSpacingB(**kwargs)

    raise ValueError(f"Unsupported train spacing mode: {spacing_cfg.mode}")


def _train_non_spatial_aug_transforms(cfg, image_keys):
    """
    build image-only training augs with shared or per-image random draws.
    """
    sampling_mode = cfg.data_pipeline.train_aug.non_spatial_sampling
    if sampling_mode == "shared":
        aug_key_groups = [image_keys]
    elif sampling_mode == "independent":
        aug_key_groups = [[key] for key in image_keys]
    else:
        raise ValueError(f"Unsupported non-spatial aug sampling mode: {sampling_mode}")

    transforms = []
    for keys in aug_key_groups:
        transforms.extend(
            [
                mT.RandGaussianNoised(
                    keys=keys,
                    prob=cfg.data_pipeline.train_aug.gaussian_noise.prob,
                    mean=cfg.data_pipeline.train_aug.gaussian_noise.mean,
                    std=cfg.data_pipeline.train_aug.gaussian_noise.std,
                    sample_std=(
                        cfg.data_pipeline.train_aug.gaussian_noise.sample_std
                    ),
                ),
                mT.RandAdjustContrastd(
                    keys=keys,
                    prob=cfg.data_pipeline.train_aug.adjust_contrast.prob,
                    gamma=OmegaConf.to_container(
                        cfg.data_pipeline.train_aug.adjust_contrast.gamma,
                        resolve=True,
                    ),
                    invert_image=(
                        cfg.data_pipeline.train_aug.adjust_contrast.invert_image
                    ),
                    retain_stats=(
                        cfg.data_pipeline.train_aug.adjust_contrast.retain_stats
                    ),
                ),
                mT.RandGaussianSmoothd(
                    keys=keys,
                    prob=cfg.data_pipeline.train_aug.gaussian_smooth.prob,
                    sigma_x=OmegaConf.to_container(
                        cfg.data_pipeline.train_aug.gaussian_smooth.sigma_x,
                        resolve=True,
                    ),
                    sigma_y=OmegaConf.to_container(
                        cfg.data_pipeline.train_aug.gaussian_smooth.sigma_y,
                        resolve=True,
                    ),
                    sigma_z=OmegaConf.to_container(
                        cfg.data_pipeline.train_aug.gaussian_smooth.sigma_z,
                        resolve=True,
                    ),
                    approx=cfg.data_pipeline.train_aug.gaussian_smooth.approx,
                ),
                mT.RandBiasFieldd(
                    keys=keys,
                    prob=cfg.data_pipeline.train_aug.bias_field.prob,
                    degree=cfg.data_pipeline.train_aug.bias_field.degree,
                    coeff_range=OmegaConf.to_container(
                        cfg.data_pipeline.train_aug.bias_field.coeff_range,
                        resolve=True,
                    ),
                ),
            ]
        )
    return transforms


def get_train_ds(cfg, seed, split: Literal["train", "val", "test"], group_size):
    """
    dataset for training a discriminator
    """

    base_ds, image_keys = get_persistent_dataset(
        cfg.data,
        seed=seed,
        split=split,
        resample_each_access=True,
    )
    patch_count = cfg.data_pipeline.patching.count
    assert (
        cfg.micro_batch_size % group_size == 0
    ), f"train batch_size must be divisible by group_size ({group_size})"
    assert (
        group_size % patch_count == 0
    ), f"group_size must be divisible by patching.count ({patch_count})"
    assert group_size >= 2 * patch_count, (
        f"group_size must be at least twice patching.count ({patch_count}) "
        "so every patch group contains at least two source volumes"
    )
    volume_group_size = group_size // patch_count

    # grouping and negative pair construction
    add_group_idx = AddGroupIndexB(
        key="group_idx",
        group_size=volume_group_size,
    )
    add_neg_indices = _get_negative_indices_transform(cfg)
    deformed_negative_cfg = cfg.data_pipeline.deformed_negative_pairs
    n_deformed_negative_copies = (
        deformed_negative_cfg.n_copies_per_positive
    )
    deform_cfg = cfg.data_pipeline.deformation_augmentation_joint
    if n_deformed_negative_copies > 0:
        assert not (
            deform_cfg.affine.enabled or deform_cfg.non_linear.enabled
        ), (
            "deformation_augmentation_joint must be disabled when "
            "deformed_negative_pairs.n_copies_per_positive > 0"
        )
        assert (
            deformed_negative_cfg.affine.enabled
            or deformed_negative_cfg.non_linear.enabled
        ), "deformed negative pairs require affine or non-linear deformation"
    add_deformed_negative_copies = AddDeformedNegativeCopiesB(
        n_copies_per_positive=n_deformed_negative_copies,
    )

    spacing = _get_train_spacing_transform(cfg, image_keys)
    patching = _get_patch_transform(cfg, image_keys, count=patch_count)
    if cfg.data_pipeline.patching.fill_mode == "duplicate":
        fill_patches = FillPatchGroupsB(
            group_key="group_idx",
            target_group_size=group_size,
        )
    elif cfg.data_pipeline.patching.fill_mode == "leave_empty":
        fill_patches = None
    else:
        raise ValueError(
            f"Unsupported patch fill_mode: {cfg.data_pipeline.patching.fill_mode}"
        )

    batch = [
        add_group_idx,
        spacing,
        patching,
    ]
    if fill_patches is not None:
        batch.append(fill_patches)
    batch.extend(
        [
            add_neg_indices,
            add_deformed_negative_copies,
        ]
    )

    post = [
        mT.ResizeWithPadOrCropd(
            keys=image_keys,
            spatial_size=OmegaConf.to_container(
                cfg.data_pipeline.patch_size, resolve=True
            ),
            mode=cfg.data_pipeline.padding.patch_mode,
            constant_values=cfg.data_pipeline.padding.patch_value,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=cfg.data_pipeline.train_aug.flip.prob,
            spatial_axis=0,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=cfg.data_pipeline.train_aug.flip.prob,
            spatial_axis=1,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=cfg.data_pipeline.train_aug.flip.prob,
            spatial_axis=2,
            lazy=True,
        ),
        mT.RandRotate90d(
            keys=image_keys,
            prob=cfg.data_pipeline.train_aug.rotate90.prob,
            max_k=cfg.data_pipeline.train_aug.rotate90.max_k,
            lazy=True,
        ),
        mT.RandAffined(
            keys=image_keys,
            prob=cfg.data_pipeline.train_aug.affine.prob,
            rotate_range=OmegaConf.to_container(
                cfg.data_pipeline.train_aug.affine.rotate_range, resolve=True
            ),
            shear_range=OmegaConf.to_container(
                cfg.data_pipeline.train_aug.affine.shear_range, resolve=True
            ),
            translate_range=OmegaConf.to_container(
                cfg.data_pipeline.train_aug.affine.translate_range, resolve=True
            ),
            scale_range=OmegaConf.to_container(
                cfg.data_pipeline.train_aug.affine.scale_range, resolve=True
            ),
            mode=cfg.data_pipeline.train_aug.affine.mode,
            padding_mode=cfg.data_pipeline.train_aug.affine.padding_mode,
            lazy=True,
        ),
    ]
    if deform_cfg.affine.enabled or deform_cfg.non_linear.enabled:
        post.append(
            _get_deformation_augmentation_transform(
                deform_cfg,
                image_keys,
            )
        )
    if n_deformed_negative_copies > 0:
        post.append(_get_deformed_negative_transform(cfg, image_keys))
    post.extend(
        [
            mT.EnsureTyped(image_keys, track_meta=False),
            *_train_non_spatial_aug_transforms(cfg, image_keys),
        ]
    )
    mask_cfg = cfg.data_pipeline.train_aug.masking
    post.append(
        RandomEllipsoidalMaskingd(
            keys=image_keys,
            spatial_shape=OmegaConf.to_container(
                cfg.data_pipeline.patch_size,
                resolve=True,
            ),
            prob=mask_cfg.prob,
            same_mask_probability=(
                mask_cfg.scenario_probabilities.same_both
            ),
            one_sided_mask_probability=(
                mask_cfg.scenario_probabilities.one
            ),
            different_masks_probability=(
                mask_cfg.scenario_probabilities.different_both
            ),
            fill_value=mask_cfg.fill_value,
            minimum_intersection_fraction=(
                mask_cfg.minimum_intersection_fraction
            ),
            max_resample_attempts=mask_cfg.max_resample_attempts,
            anchor_scale_min=mask_cfg.anchor.scale_min,
            anchor_scale_max=mask_cfg.anchor.scale_max,
            anchor_scale_power=mask_cfg.anchor.scale_power,
            anchor_radius_coupling=mask_cfg.anchor.radius_coupling,
            normal_radius_min=mask_cfg.radii.normal_min,
            normal_radius_max=mask_cfg.radii.normal_max,
            tangent_radius_min=mask_cfg.radii.tangent_min,
            tangent_radius_max=mask_cfg.radii.tangent_max,
            radius_power=mask_cfg.radii.power,
            deformation_amplitude_min=(
                mask_cfg.nonlinear_deformation.amplitude_min
            ),
            deformation_amplitude_max=(
                mask_cfg.nonlinear_deformation.amplitude_max
            ),
            deformation_amplitude_power=(
                mask_cfg.nonlinear_deformation.amplitude_power
            ),
        )
    )

    train_ds = BatchTransformDataset(
        base_dataset=base_ds,
        pre_transform=None,
        batch_transform=BatchTransformCompose(batch),
        post_transform=mT.Compose(post, lazy=None),
        scipy_lazy=cfg.data.backend.scipy_lazy,
        resolve_io=cfg.data.backend.resolve_io,
    )
    return train_ds


def get_val_ds(cfg, seed, split: Literal["train", "val", "test"]):
    """
    dataset for validation during training of a discriminator
    """
    base_ds, image_keys = get_persistent_dataset(
        cfg.data,
        seed=seed,
        split=split,
        resample_each_access=False,
    )

    val_spacing_cfg = cfg.data_pipeline.spacing.val
    pixdim_choices = np.linspace(
        OmegaConf.to_container(val_spacing_cfg.pixdim_min, resolve=True),
        OmegaConf.to_container(val_spacing_cfg.pixdim_max, resolve=True),
        val_spacing_cfg.num_spacings,
    ).tolist()
    assert cfg.effective_val_batch_size % cfg.val_patches_per_volume == 0, (
        "effective_val_batch_size must be divisible by val_patches_per_volume"
    )
    volume_batch_size = (
        cfg.effective_val_batch_size // cfg.val_patches_per_volume
    )
    assert volume_batch_size % val_spacing_cfg.num_spacings == 0, (
        f"validation source-volume batch size must be divisible by the number "
        f"of pixdim choices "
        f"({val_spacing_cfg.num_spacings})"
    )
    volume_group_size = volume_batch_size // val_spacing_cfg.num_spacings

    add_group_idx = AddGroupIndexB(
        key="group_idx",
        group_size=volume_group_size,
    )
    spacing = FixedDiscreteSpacingGroupedB(
        keys=image_keys,
        group_key="group_idx",
        pixdim_choices=pixdim_choices,
        spacing_key="spacing",
        padding_mode=cfg.data_pipeline.padding.resampling_mode,
        lazy=True,
    )
    patching = AdjacentPatchesB(
        keys=image_keys,
        patch_size=OmegaConf.to_container(
            cfg.data_pipeline.patch_size,
            resolve=True,
        ),
        count=cfg.val_patches_per_volume,
        lazy=True,
    )
    add_neg_indices = AddDerangedNegativeIndicesB(
        key="neg_indices",
        group_key="group_idx",
    )
    batch = [
        add_group_idx,
        spacing,
        patching,
        add_neg_indices,
    ]

    post = [
        mT.ResizeWithPadOrCropd(
            keys=image_keys,
            spatial_size=OmegaConf.to_container(
                cfg.data_pipeline.patch_size, resolve=True
            ),
            mode=cfg.data_pipeline.padding.patch_mode,
            constant_values=cfg.data_pipeline.padding.patch_value,
            lazy=True,
        ),
        mT.EnsureTyped(image_keys, track_meta=False),
    ]

    val_ds = BatchTransformDataset(
        base_dataset=base_ds,
        pre_transform=None,
        batch_transform=BatchTransformCompose(batch),
        post_transform=mT.Compose(post, lazy=None),
        scipy_lazy=cfg.data.backend.scipy_lazy,
        resolve_io=cfg.data.backend.resolve_io,
    )
    return val_ds
