import numpy as np
import torch

from data.dataset import get_persistent_dataset


def _plain_value(value):
    return value.item() if hasattr(value, "item") else value


def _spacing_xyz(value):
    affine = torch.as_tensor(value.affine, dtype=torch.float64)
    return torch.linalg.vector_norm(affine[:3, :3], dim=0).tolist()


class NativePositivePatchDataset:
    """choose one aligned native-spacing patch location per logical sample.

    full source volumes stay intact so lazy deformations can sample around it.
    """

    def __init__(self, base_dataset, selection_cfg, seed):
        self.base_dataset = base_dataset
        self.patch_size = tuple(int(v) for v in selection_cfg.patch_size)
        self.source_margin = tuple(
            int(v) for v in selection_cfg.source_margin_voxels
        )
        self.patch_location = selection_cfg.patch_location
        self.foreground_sampling = selection_cfg.foreground_sampling
        self.seed = int(seed)
        assert len(self.patch_size) == 3, "controlled deformation patches must be 3d"
        assert len(self.source_margin) == 3, "source margin must be 3d"
        assert all(v > 0 for v in self.patch_size), "patch sizes must be positive"
        assert all(v >= 0 for v in self.source_margin), "source margins must be nonnegative"
        assert self.patch_location in (
            "center",
            "random",
        ), "patch_location must be center or random"
        assert self.foreground_sampling == "center_voxel", (
            "controlled deformation patches must sample centers from foreground"
        )
        n_samples = selection_cfg.n_samples
        self.n_samples = (
            len(base_dataset)
            if n_samples is None
            else min(int(n_samples), len(base_dataset))
        )
        assert self.n_samples > 0, "controlled deformation eval needs at least one sample"

    def __len__(self):
        return self.n_samples

    def _crop_starts(self, foreground_mask, index):
        rng = np.random.default_rng(self.seed + index)
        spatial_shape = tuple(int(v) for v in foreground_mask.shape[1:])
        minimum_centers = []
        maximum_centers = []
        for size, target, margin in zip(
            spatial_shape,
            self.patch_size,
            self.source_margin,
        ):
            minimum_start = margin
            maximum_start = size - target - margin
            assert maximum_start >= minimum_start, (
                f"native volume axis size {size} cannot fit patch size {target} "
                f"with source margin {margin}"
            )
            center_offset = target // 2
            minimum_centers.append(minimum_start + center_offset)
            maximum_centers.append(maximum_start + center_offset)

        mask = torch.as_tensor(foreground_mask).bool()
        assert tuple(int(v) for v in mask.shape) == (1, *spatial_shape), (
            "foreground mask must match the native image shape"
        )
        eligible_region = mask[
            0,
            minimum_centers[0] : maximum_centers[0] + 1,
            minimum_centers[1] : maximum_centers[1] + 1,
            minimum_centers[2] : maximum_centers[2] + 1,
        ]
        eligible_centers = torch.nonzero(eligible_region, as_tuple=False)
        assert len(eligible_centers) > 0, (
            "foreground mask has no eligible patch center after applying source margins"
        )
        eligible_centers += torch.tensor(minimum_centers)
        if self.patch_location == "center":
            volume_center = torch.tensor(
                [(size - 1.0) / 2.0 for size in spatial_shape]
            )
            squared_distances = torch.square(
                eligible_centers.float() - volume_center
            ).sum(dim=1)
            center = eligible_centers[torch.argmin(squared_distances)]
        else:
            center = eligible_centers[int(rng.integers(len(eligible_centers)))]
        return tuple(
            int(center_value) - target // 2
            for center_value, target in zip(center.tolist(), self.patch_size)
        )

    def __getitem__(self, index):
        sample = self.base_dataset[index]
        fixed_value = sample["c1"]
        moving_value = sample["c2"]
        assert fixed_value.shape == moving_value.shape, (
            f"positive pairs must have matching native shapes, got "
            f"{fixed_value.shape} and {moving_value.shape}"
        )
        foreground_mask = sample["foreground_mask"]
        spacing_xyz = _spacing_xyz(fixed_value)
        starts = self._crop_starts(foreground_mask, index)
        patch_slices = tuple(
            slice(start, start + size)
            for start, size in zip(starts, self.patch_size)
        )
        foreground_fraction = float(
            torch.as_tensor(foreground_mask)[(0, *patch_slices)]
            .float()
            .mean()
            .item()
        )
        return {
            "sample_id": str(_plain_value(sample["id"])),
            "orig_id": str(_plain_value(sample["orig_id"])),
            "category": str(_plain_value(sample["category"])),
            "variant": str(_plain_value(sample["variant"])),
            "modality_c1": str(_plain_value(sample["modality_c1"])),
            "modality_c2": str(_plain_value(sample["modality_c2"])),
            "fixed_volume": fixed_value,
            "moving_volume": moving_value,
            "spacing_xyz": spacing_xyz,
            "patch_start_xyz": list(starts),
            "patch_size_xyz": list(self.patch_size),
            "source_margin_xyz": list(self.source_margin),
            "patch_foreground_fraction": foreground_fraction,
        }


def build_native_positive_patch_dataset(data_cfg, selection_cfg, seed):
    """build the standalone eval dataset without changing native spacing."""
    base_dataset, image_keys = get_persistent_dataset(
        data_cfg,
        seed=seed,
        split=selection_cfg.split,
        resample_each_access=False,
        extra_keys=("foreground_mask",),
    )
    assert image_keys == ["c1", "c2"], "controlled deformation eval expects c1/c2 pairs"
    return NativePositivePatchDataset(
        base_dataset=base_dataset,
        selection_cfg=selection_cfg,
        seed=seed,
    )
