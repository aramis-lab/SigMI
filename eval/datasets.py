from typing import Literal

import monai.transforms as mT
from omegaconf import OmegaConf
from torch.utils.data import Subset

from data.batch_transform import BatchTransformDataset
from data.dataset import get_persistent_dataset
from data.wrappers import RepeatedDataset


def get_cbr_dataset(
    cfg,
    seed,
    split: Literal["train", "val", "test"],
    spacing,
):
    """adapt the canonical dataset for content-based retrieval evaluation."""
    base_dataset, image_keys = get_persistent_dataset(
        cfg.data,
        seed=seed,
        split=split,
        resample_each_access=False,
    )
    patch_size = OmegaConf.to_container(cfg.patch_size, resolve=True)
    if cfg.patch_location_mode == "random":
        patch_crop = mT.RandSpatialCropd(
            keys=image_keys,
            roi_size=patch_size,
            random_size=False,
            lazy=True,
        )
    elif cfg.patch_location_mode == "center":
        patch_crop = mT.CenterSpatialCropd(
            keys=image_keys,
            roi_size=patch_size,
            lazy=True,
        )
    else:
        raise ValueError(
            f"Unsupported CBR patch location mode: {cfg.patch_location_mode}"
        )

    pre_transform = mT.Compose(
        [
            mT.Spacingd(
                keys=image_keys,
                pixdim=spacing,
                mode=("trilinear",) * len(image_keys),
                lazy=True,
            ),
            patch_crop,
            mT.ResizeWithPadOrCropd(
                keys=image_keys,
                spatial_size=patch_size,
                lazy=True,
            ),
            mT.EnsureTyped(image_keys, track_meta=False),
        ],
        lazy=None,
    )
    dataset = BatchTransformDataset(
        base_dataset=base_dataset,
        pre_transform=pre_transform,
        batch_transform=None,
        post_transform=None,
        scipy_lazy=cfg.data.backend.scipy_lazy,
        resolve_io=cfg.data.backend.resolve_io,
    )
    if cfg.n_samples is not None:
        dataset = Subset(dataset, indices=range(min(int(cfg.n_samples), len(dataset))))
    return RepeatedDataset(dataset, repeats=cfg.patches_per_sample)


def get_km_dataset(cfg, seed, split: Literal["train", "val", "test"]):
    """adapt the canonical native-resolution dataset for keypoint matching."""
    assert cfg.data.preprocessing.crop_foreground.enabled, (
        "KM eval requires data.preprocessing.crop_foreground.enabled=true"
    )
    base_dataset, image_keys = get_persistent_dataset(
        cfg.data,
        seed=seed,
        split=split,
        resample_each_access=False,
    )
    dataset = BatchTransformDataset(
        base_dataset=base_dataset,
        pre_transform=mT.EnsureTyped(image_keys, track_meta=False),
        batch_transform=None,
        post_transform=None,
        scipy_lazy=cfg.data.backend.scipy_lazy,
        resolve_io=cfg.data.backend.resolve_io,
    )
    if cfg.n_samples is not None:
        dataset = Subset(dataset, indices=range(min(int(cfg.n_samples), len(dataset))))
    return dataset
