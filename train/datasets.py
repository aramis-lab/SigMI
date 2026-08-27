import logging
from typing import Literal

import monai.transforms as mT
import numpy as np
from omegaconf import OmegaConf

from data.dataset import get_persistent_dataset
from data.batch_transform import (
    AddDerangementPartnerIndicesB,
    ApplySampleTransformsB,
    BatchTransformCompose,
    SpacingBatchTransformDataset,
)
from train.data_transforms import (
    AdjacentPatchesB,
    RandomNonOverlappingPatchesB,
    MicroBatchPatchesB,
    RequestedSpacingB,
    OriginalSpacingB,
    MixupB,
)
from train.ellipsoidal_masks import RandomEllipsoidalMaskingd

logger = logging.getLogger(__name__)


def _get_patch_transform(data_pipeline_cfg, image_keys, count):
    patch_kwargs = {
        "keys": image_keys,
        "patch_size": OmegaConf.to_container(
            data_pipeline_cfg.patch_size, resolve=True
        ),
        "count": count,
        "lazy": True,
    }
    if data_pipeline_cfg.patching.strategy == "random_non_overlapping":
        return RandomNonOverlappingPatchesB(**patch_kwargs)
    if data_pipeline_cfg.patching.strategy == "adjacent":
        return AdjacentPatchesB(**patch_kwargs)
    raise ValueError(
        f"Unsupported patching strategy: {data_pipeline_cfg.patching.strategy}"
    )


def _train_non_spatial_aug_transforms(data_pipeline_cfg, image_keys):
    """
    build image-only training augs with shared or per-image random draws.
    """
    sampling_mode = data_pipeline_cfg.train_aug.non_spatial_sampling
    if sampling_mode == "shared":
        aug_key_groups = [image_keys]
    elif sampling_mode == "independent":
        aug_key_groups = [[key] for key in image_keys]
    else:
        raise ValueError(f"Unsupported non-spatial aug sampling mode: {sampling_mode}")

    return [
        transform
        for keys in aug_key_groups
        for transform in (
            mT.RandGaussianNoised(
                keys=keys,
                prob=data_pipeline_cfg.train_aug.gaussian_noise.prob,
                mean=data_pipeline_cfg.train_aug.gaussian_noise.mean,
                std=data_pipeline_cfg.train_aug.gaussian_noise.std,
                sample_std=(
                    data_pipeline_cfg.train_aug.gaussian_noise.sample_std
                ),
            ),
            mT.RandAdjustContrastd(
                keys=keys,
                prob=data_pipeline_cfg.train_aug.adjust_contrast.prob,
                gamma=OmegaConf.to_container(
                    data_pipeline_cfg.train_aug.adjust_contrast.gamma,
                    resolve=True,
                ),
                invert_image=(
                    data_pipeline_cfg.train_aug.adjust_contrast.invert_image
                ),
                retain_stats=(
                    data_pipeline_cfg.train_aug.adjust_contrast.retain_stats
                ),
            ),
            mT.RandGaussianSmoothd(
                keys=keys,
                prob=data_pipeline_cfg.train_aug.gaussian_smooth.prob,
                sigma_x=OmegaConf.to_container(
                    data_pipeline_cfg.train_aug.gaussian_smooth.sigma_x,
                    resolve=True,
                ),
                sigma_y=OmegaConf.to_container(
                    data_pipeline_cfg.train_aug.gaussian_smooth.sigma_y,
                    resolve=True,
                ),
                sigma_z=OmegaConf.to_container(
                    data_pipeline_cfg.train_aug.gaussian_smooth.sigma_z,
                    resolve=True,
                ),
                approx=data_pipeline_cfg.train_aug.gaussian_smooth.approx,
            ),
            mT.RandBiasFieldd(
                keys=keys,
                prob=data_pipeline_cfg.train_aug.bias_field.prob,
                degree=data_pipeline_cfg.train_aug.bias_field.degree,
                coeff_range=OmegaConf.to_container(
                    data_pipeline_cfg.train_aug.bias_field.coeff_range,
                    resolve=True,
                ),
            ),
        )
    ]


def get_train_ds(cfg, data_cfg, seed, split: Literal["train", "val", "test"]):
    """
    dataset for training a discriminator
    """

    base_ds, image_keys = get_persistent_dataset(
        data_cfg,
        seed=seed,
        split=split,
        resample_each_access=True,
    )
    train_cfg = cfg
    data_pipeline_cfg = data_cfg.data_pipeline
    patch_count = data_pipeline_cfg.patching.count
    assert patch_count < train_cfg.micro_batch_size, (
        "training requires at least two source volumes per microbatch"
    )

    spacing_cfg = data_pipeline_cfg.spacing.train
    if spacing_cfg.mode == "original":
        spacing = OriginalSpacingB(
            keys=image_keys,
            request_key="requested_spacing",
            spacing_key="spacing",
        )
    else:
        spacing = RequestedSpacingB(
            keys=image_keys,
            request_key="requested_spacing",
            spacing_key="spacing",
            padding_mode=data_pipeline_cfg.padding.resampling_mode,
            lazy=True,
        )
    patching = _get_patch_transform(
        data_pipeline_cfg,
        image_keys,
        count=patch_count,
    )
    patching = MicroBatchPatchesB(
        patch_transform=patching,
        target_micro_batch_size=train_cfg.micro_batch_size,
    )

    sample_transforms = [
        mT.ResizeWithPadOrCropd(
            keys=image_keys,
            spatial_size=OmegaConf.to_container(
                data_pipeline_cfg.patch_size,
                resolve=True,
            ),
            mode=data_pipeline_cfg.padding.patch_mode,
            constant_values=data_pipeline_cfg.padding.patch_value,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=data_pipeline_cfg.train_aug.flip.prob,
            spatial_axis=0,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=data_pipeline_cfg.train_aug.flip.prob,
            spatial_axis=1,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=data_pipeline_cfg.train_aug.flip.prob,
            spatial_axis=2,
            lazy=True,
        ),
        mT.RandRotate90d(
            keys=image_keys,
            prob=data_pipeline_cfg.train_aug.rotate90.prob,
            max_k=data_pipeline_cfg.train_aug.rotate90.max_k,
            lazy=True,
        ),
        mT.RandAffined(
            keys=image_keys,
            prob=data_pipeline_cfg.train_aug.affine.prob,
            rotate_range=OmegaConf.to_container(
                data_pipeline_cfg.train_aug.affine.rotate_range,
                resolve=True,
            ),
            shear_range=OmegaConf.to_container(
                data_pipeline_cfg.train_aug.affine.shear_range,
                resolve=True,
            ),
            translate_range=OmegaConf.to_container(
                data_pipeline_cfg.train_aug.affine.translate_range,
                resolve=True,
            ),
            scale_range=OmegaConf.to_container(
                data_pipeline_cfg.train_aug.affine.scale_range,
                resolve=True,
            ),
            mode=data_pipeline_cfg.train_aug.affine.mode,
            padding_mode=data_pipeline_cfg.train_aug.affine.padding_mode,
            lazy=True,
        ),
        mT.EnsureTyped(image_keys, track_meta=False),
        *_train_non_spatial_aug_transforms(data_pipeline_cfg, image_keys),
    ]

    partner_index_key = "mixup_partner_index"
    mixup_transform = MixupB(
        keys=[image_keys[1]],
        alpha_key="mixup_alpha",
        partner_index_key=partner_index_key,
        enabled=train_cfg.mixup.enabled,
        distribution=train_cfg.mixup.distribution,
        alpha_min=train_cfg.mixup.alpha_min,
        alpha_max=train_cfg.mixup.alpha_max,
    )
    batch_transform = BatchTransformCompose(
        [
            spacing,
            patching,
            *(
                [
                    AddDerangementPartnerIndicesB(
                        group_key="id",
                        partner_index_key=partner_index_key,
                    )
                ]
                if train_cfg.mixup.enabled
                else []
            ),
            ApplySampleTransformsB(sample_transforms),
            mixup_transform,
        ]
    )

    mask_cfg = data_pipeline_cfg.train_aug.masking
    masking_transform = RandomEllipsoidalMaskingd(
        keys=image_keys,
        spatial_shape=OmegaConf.to_container(
            data_pipeline_cfg.patch_size,
            resolve=True,
        ),
        prob=mask_cfg.prob,
        same_mask_probability=mask_cfg.scenario_probabilities.same_both,
        one_sided_mask_probability=mask_cfg.scenario_probabilities.one,
        different_masks_probability=(
            mask_cfg.scenario_probabilities.different_both
        ),
        fill_value=mask_cfg.fill_value,
        minimum_intersection_fraction=mask_cfg.minimum_intersection_fraction,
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

    return SpacingBatchTransformDataset(
        base_dataset=base_ds,
        pre_transform=None,
        batch_transform=batch_transform,
        post_transform=masking_transform,
        scipy_lazy=data_cfg.backend.scipy_lazy,
        resolve_io=data_cfg.backend.resolve_io,
        spacing_request_key="requested_spacing",
    )


def val_pixdim_choices(data_cfg):
    """discrete validation spacings, evenly spaced between the configured bounds."""
    val_spacing_cfg = data_cfg.data_pipeline.spacing.val
    return np.linspace(
        OmegaConf.to_container(val_spacing_cfg.pixdim_min, resolve=True),
        OmegaConf.to_container(val_spacing_cfg.pixdim_max, resolve=True),
        val_spacing_cfg.num_spacings,
    ).tolist()


def get_val_ds(cfg, data_cfg, seed, split: Literal["train", "val", "test"]):
    """
    dataset for validation during training of a discriminator
    """
    base_ds, image_keys = get_persistent_dataset(
        data_cfg,
        seed=seed,
        split=split,
        resample_each_access=False,
    )

    train_cfg = cfg
    data_pipeline_cfg = data_cfg.data_pipeline
    assert train_cfg.val_micro_batch_size % train_cfg.val_patches_per_volume == 0, (
        "val_micro_batch_size must be divisible by val_patches_per_volume"
    )

    spacing = RequestedSpacingB(
        keys=image_keys,
        request_key="requested_spacing",
        spacing_key="spacing",
        padding_mode=data_pipeline_cfg.padding.resampling_mode,
        lazy=True,
    )
    patching = MicroBatchPatchesB(
        patch_transform=AdjacentPatchesB(
            keys=image_keys,
            patch_size=OmegaConf.to_container(
                data_pipeline_cfg.patch_size,
                resolve=True,
            ),
            count=train_cfg.val_patches_per_volume,
            lazy=True,
        ),
        target_micro_batch_size=train_cfg.val_micro_batch_size,
    )
    return SpacingBatchTransformDataset(
        base_dataset=base_ds,
        pre_transform=None,
        batch_transform=BatchTransformCompose(
            [
                spacing,
                patching,
                ApplySampleTransformsB(
                    [
                        mT.ResizeWithPadOrCropd(
                            keys=image_keys,
                            spatial_size=OmegaConf.to_container(
                                data_pipeline_cfg.patch_size,
                                resolve=True,
                            ),
                            mode=data_pipeline_cfg.padding.patch_mode,
                            constant_values=(
                                data_pipeline_cfg.padding.patch_value
                            ),
                            lazy=True,
                        ),
                        mT.EnsureTyped(image_keys, track_meta=False),
                    ]
                ),
            ]
        ),
        post_transform=None,
        scipy_lazy=data_cfg.backend.scipy_lazy,
        resolve_io=data_cfg.backend.resolve_io,
        spacing_request_key="requested_spacing",
    )
