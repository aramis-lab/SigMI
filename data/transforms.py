import copy

import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import (
    Spacingd,
    MapTransform,
    RandomizableTransform,
    LazyTransform,
    SpatialCropd,
)
from monai.utils.enums import PatchKeys
from monai_npy.nonlinear import BSplineFreeFormDeformationd


def _copy_patch_sample(sample):
    """
    copy a sample for another patch without copying image storage.
    metatensor wrappers need independent lazy queues but can share the mmap tensor.
    """
    copied = {}
    for key, value in sample.items():
        if isinstance(value, MetaTensor):
            metatensor = value
            value = MetaTensor(metatensor.as_tensor(), affine=metatensor.affine)
            value.meta = copy.copy(metatensor.meta)
            value.applied_operations = list(metatensor.applied_operations)
            for operation in metatensor.pending_operations:
                value.push_pending_operation(copy.copy(operation))
        copied[key] = value
    return copied


class AddGroupIndexB(RandomizableTransform):
    def __init__(self, key, group_size, atomic_key=None):
        """
        assign random fixed-size groups within a batch.
        atomic_key keeps all samples with one metadata value in the same group.
        """
        RandomizableTransform.__init__(self)
        self.key = key
        self.group_size = group_size
        self.atomic_key = atomic_key
        assert self.group_size >= 1, "group size must be >= 1"

    def random_group_indices(self, units):
        n_samples = sum(len(unit) for unit in units)
        assert (
            n_samples % self.group_size == 0
        ), f"grouping requires group size {self.group_size} to divide {n_samples}"

        perm = torch.as_tensor(self.R.permutation(len(units)))
        group_indices = {}
        group_idx = 0
        samples_in_group = 0
        for unit_pos in perm:
            unit = units[unit_pos.item()]
            assert samples_in_group + len(unit) <= self.group_size, (
                f"atomic group size {len(unit)} does not fit into group size "
                f"{self.group_size}"
            )
            for sample_idx in unit:
                group_indices[sample_idx] = group_idx
            samples_in_group += len(unit)
            if samples_in_group == self.group_size:
                group_idx += 1
                samples_in_group = 0

        assert samples_in_group == 0, "grouping left an incomplete group"
        return group_indices

    def __call__(self, batch_list):
        batch_size = len(batch_list)

        if self.atomic_key is None:
            units = [[i] for i in range(batch_size)]
        else:
            atomic_groups = {}
            for i, sample in enumerate(batch_list):
                atomic_groups.setdefault(sample[self.atomic_key], []).append(i)
            units = list(atomic_groups.values())

        group_indices = self.random_group_indices(units=units)
        for i in range(batch_size):
            batch_list[i][self.key] = group_indices[i]

        return batch_list


class RandGaussianBSplineFreeFormDeformationd(
    RandomizableTransform, MapTransform, LazyTransform
):
    def __init__(
        self,
        keys,
        control_grid_shape,
        sigma,
        sigma_scale: float = 1.0,
        prob: float = 0.1,
        mode: str | int = "bilinear",
        padding_mode: str = "border",
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        sample Gaussian B-spline control-point displacements.
        this is a policy wrapper around the fixed B-spline lazy interface.
        """
        RandomizableTransform.__init__(self, prob=prob)
        MapTransform.__init__(self, keys, allow_missing_keys)
        LazyTransform.__init__(self, lazy=lazy)

        self.control_grid_shape = tuple(int(v) for v in control_grid_shape)
        self.sigma = float(sigma)
        self.sigma_scale = float(sigma_scale)
        self.mode = mode
        self.padding_mode = padding_mode
        self.control_points = None

        assert len(self.control_grid_shape) == 3, (
            f"control_grid_shape must be 3D, got {self.control_grid_shape}"
        )
        assert all(v >= 4 for v in self.control_grid_shape), (
            "cubic B-spline sampling requires at least four control points per axis"
        )
        assert self.sigma >= 0.0, f"sigma must be non-negative, got {self.sigma}"
        assert self.sigma_scale >= 0.0, (
            f"sigma_scale must be non-negative, got {self.sigma_scale}"
        )

    def randomize(self, data=None) -> None:
        super().randomize(data)
        sigma_ffd = self.sigma * self.sigma_scale
        self.control_points = self.R.normal(
            loc=0.0,
            scale=sigma_ffd,
            size=(3, *self.control_grid_shape),
        ).astype(np.float32)

    def __call__(self, data, lazy=None):
        self.randomize(None)
        if not self._do_transform:
            return dict(data)

        transform = BSplineFreeFormDeformationd(
            keys=self.keys,
            control_points=self.control_points,
            mode=self.mode,
            padding_mode=self.padding_mode,
            allow_missing_keys=self.allow_missing_keys,
            lazy=self.lazy if lazy is None else lazy,
        )
        return transform(data)


class _PatchSamplerB(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        patch_size,
        count,
        count_bins=None,
        patch_id_key="patch_id",
        patch_location_key="patch_location",
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        sample multiple non-overlapping patches per volume and flatten the batch.
        patch locations are chosen on the post-spacing voxel grid.
        """
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self)
        LazyTransform.__init__(self, lazy=lazy)

        self.patch_size = tuple(int(v) for v in patch_size)
        self.count = int(count)
        self.count_bins = (
            [
                {
                    "upper": float(bin_cfg["upper"]),
                    "count": int(bin_cfg["count"]),
                }
                for bin_cfg in count_bins
            ]
            if count_bins is not None
            else None
        )
        self.patch_id_key = patch_id_key
        self.patch_location_key = patch_location_key
        self._offset_grid_cache = {}

        assert self.count >= 1, "patching.count must be >= 1"
        assert len(self.patch_size) == 3, "patching expects 3D patch_size"
        assert all(v > 0 for v in self.patch_size), "patch_size values must be > 0"
        if self.count_bins is not None:
            assert self.count_bins[-1]["count"] == 1, "last patch count bin must use count 1"
            assert self.count_bins[0]["count"] == self.count, (
                "first patch count bin must match patching.count"
            )

    def _spatial_shape(self, sample):
        shapes = []
        for key in self.keys:
            value = sample[key]
            if isinstance(value, MetaTensor):
                shape = tuple(int(v) for v in value.peek_pending_shape())
            else:
                shape = tuple(int(v) for v in value.shape[1:])
            assert len(shape) == 3, f"patching expects 3D image shape, got {shape}"
            shapes.append(shape)

        first_shape = shapes[0]
        assert all(shape == first_shape for shape in shapes), (
            f"patching requires matching modality shapes, got {shapes}"
        )
        return first_shape

    def _axis_offset_buckets(self, axis_size, patch_axis_size):
        if axis_size <= patch_axis_size:
            return [(1, 0, 1)]

        max_offset = min(patch_axis_size - 1, axis_size - patch_axis_size)
        high_grid_size = 1 + (axis_size - patch_axis_size) // patch_axis_size
        remainder = (axis_size - patch_axis_size) % patch_axis_size
        split = min(remainder, max_offset) + 1

        buckets = [(high_grid_size, 0, split)]
        if split <= max_offset:
            buckets.append((high_grid_size - 1, split, max_offset + 1))
        return buckets

    def _offset_grid_candidates(self, spatial_shape, count):
        cache_key = (spatial_shape, count)
        if cache_key in self._offset_grid_cache:
            return self._offset_grid_cache[cache_key]

        axis_buckets = [
            self._axis_offset_buckets(axis_size, patch_axis_size)
            for axis_size, patch_axis_size in zip(spatial_shape, self.patch_size)
        ]
        candidates = []
        cumulative_weights = []
        total_weight = 0
        for z_bucket in axis_buckets[0]:
            for y_bucket in axis_buckets[1]:
                for x_bucket in axis_buckets[2]:
                    grid_shape = (z_bucket[0], y_bucket[0], x_bucket[0])
                    if np.prod(grid_shape) < count:
                        continue
                    weight = (
                        (z_bucket[2] - z_bucket[1])
                        * (y_bucket[2] - y_bucket[1])
                        * (x_bucket[2] - x_bucket[1])
                    )
                    total_weight += weight
                    candidates.append((z_bucket, y_bucket, x_bucket, grid_shape))
                    cumulative_weights.append(total_weight)

        if not candidates:
            raise ValueError(
                f"Cannot sample {count} non-overlapping patches of size "
                f"{self.patch_size} from shape {spatial_shape}"
            )

        cached = (candidates, cumulative_weights, total_weight)
        self._offset_grid_cache[cache_key] = cached
        return cached

    def _sample_offset_and_grid_shape(self, spatial_shape, count):
        candidates, cumulative_weights, total_weight = self._offset_grid_candidates(
            spatial_shape=spatial_shape,
            count=count,
        )
        random_weight = self.R.randint(total_weight)
        candidate_idx = int(
            np.searchsorted(cumulative_weights, random_weight, side="right")
        )
        z_bucket, y_bucket, x_bucket, grid_shape = candidates[candidate_idx]
        offset = (
            int(self.R.randint(z_bucket[1], z_bucket[2])),
            int(self.R.randint(y_bucket[1], y_bucket[2])),
            int(self.R.randint(x_bucket[1], x_bucket[2])),
        )
        return offset, grid_shape

    def _flat_to_grid_index(self, flat_idx, grid_shape):
        axis_1 = grid_shape[1]
        axis_2 = grid_shape[2]
        grid_idx_0 = flat_idx // (axis_1 * axis_2)
        rem = flat_idx % (axis_1 * axis_2)
        return (
            int(grid_idx_0),
            int(rem // axis_2),
            int(rem % axis_2),
        )

    def _sample_unique_grid_indices(self, grid_shape, count):
        total = int(np.prod(grid_shape))
        assert count <= total, (
            f"cannot sample {count} grid indices from grid shape {grid_shape}"
        )

        selected = set()
        while len(selected) < count:
            selected.add(int(self.R.randint(total)))
        return [
            self._flat_to_grid_index(flat_idx=flat_idx, grid_shape=grid_shape)
            for flat_idx in selected
        ]

    def _sample_grid_index(self, grid_shape):
        total = int(np.prod(grid_shape))
        return self._flat_to_grid_index(
            flat_idx=int(self.R.randint(total)),
            grid_shape=grid_shape,
        )

    def _neighbors(self, grid_index, grid_shape):
        neighbors = []
        for axis in range(3):
            for delta in [-1, 1]:
                neighbor = list(grid_index)
                neighbor[axis] += delta
                if 0 <= neighbor[axis] < grid_shape[axis]:
                    neighbors.append(tuple(neighbor))
        return neighbors

    def _grid_to_start(self, offset, grid_index):
        return tuple(
            int(axis_offset + axis_grid_idx * patch_axis_size)
            for axis_offset, axis_grid_idx, patch_axis_size in zip(
                offset, grid_index, self.patch_size
            )
        )

    def _assert_non_overlapping(self, starts):
        for left_idx, left_start in enumerate(starts):
            left_end = tuple(
                start + size for start, size in zip(left_start, self.patch_size)
            )
            for right_start in starts[left_idx + 1 :]:
                right_end = tuple(
                    start + size
                    for start, size in zip(right_start, self.patch_size)
                )
                overlaps = all(
                    left_start[axis] < right_end[axis]
                    and right_start[axis] < left_end[axis]
                    for axis in range(3)
                )
                if overlaps:
                    raise ValueError(
                        f"Sampled overlapping patches at {left_start} and "
                        f"{right_start}"
                    )

    def _sample_grid_indices(self, grid_shape, count):
        raise NotImplementedError

    def _sample_starts(self, spatial_shape, count):
        offset, grid_shape = self._sample_offset_and_grid_shape(spatial_shape, count)
        grid_indices = self._sample_grid_indices(grid_shape, count)
        starts = [self._grid_to_start(offset, grid_index) for grid_index in grid_indices]
        self._assert_non_overlapping(starts)
        return starts

    def _set_patch_meta(self, sample, start, count):
        location = np.asarray(start, dtype=np.int64).reshape(3, 1)
        for key in self.keys:
            value = sample[key]
            if isinstance(value, MetaTensor):
                value.meta[PatchKeys.LOCATION] = location
                value.meta[PatchKeys.COUNT] = count

    def _count_for_sample(self, sample):
        if self.count_bins is None:
            return self.count

        spacing = sample["spacing"]
        spacing_value = float(torch.as_tensor(spacing).max().item())
        for bin_cfg in self.count_bins:
            if spacing_value <= bin_cfg["upper"]:
                return bin_cfg["count"]
        raise ValueError(f"No patch count bin covers spacing {spacing_value}")

    def _make_patch_sample(self, sample, patch_idx, start, lazy, count):
        end = tuple(
            axis_start + axis_size for axis_start, axis_size in zip(start, self.patch_size)
        )
        patch_sample = _copy_patch_sample(sample)
        crop = SpatialCropd(
            keys=self.keys,
            roi_start=start,
            roi_end=end,
            lazy=lazy,
        )
        patch_sample = crop(patch_sample)
        patch_sample[self.patch_id_key] = patch_idx
        patch_sample[self.patch_location_key] = torch.as_tensor(start, dtype=torch.long)
        self._set_patch_meta(patch_sample, start, count)
        return patch_sample

    def __call__(self, batch_list, lazy=None):
        flattened = []
        lazy_ = self.lazy if lazy is None else lazy
        for sample in batch_list:
            spatial_shape = self._spatial_shape(sample)
            count = self._count_for_sample(sample)
            starts = self._sample_starts(spatial_shape, count)
            patch_samples = [
                self._make_patch_sample(
                    sample=sample,
                    patch_idx=patch_idx,
                    start=start,
                    lazy=lazy_,
                    count=count,
                )
                for patch_idx, start in enumerate(starts)
            ]
            flattened.extend(patch_samples)

        return flattened


class FillPatchGroupsB:
    def __init__(self, group_key, target_group_size, patch_id_key="patch_id"):
        """
        fill short patch groups by duplicating existing samples.
        duplicated metatensors get independent lazy queues.
        """
        self.group_key = group_key
        self.target_group_size = int(target_group_size)
        self.patch_id_key = patch_id_key
        assert self.target_group_size >= 1, "target_group_size must be >= 1"

    def __call__(self, batch_list):
        groups = {}
        for sample in batch_list:
            groups.setdefault(sample[self.group_key], []).append(sample)

        filled = []
        for group_samples in groups.values():
            assert len(group_samples) >= 1, "cannot fill an empty group"
            assert len(group_samples) <= self.target_group_size, (
                f"group has {len(group_samples)} samples, expected at most "
                f"{self.target_group_size}"
            )
            source_samples = list(group_samples)
            filled_group = list(source_samples)
            source_idx = 0
            while len(filled_group) < self.target_group_size:
                sample = _copy_patch_sample(source_samples[source_idx])
                sample[self.patch_id_key] = len(filled_group)
                filled_group.append(sample)
                source_idx = (source_idx + 1) % len(source_samples)
            filled.extend(filled_group)

        return filled


class RandomNonOverlappingPatchesB(_PatchSamplerB):
    def _sample_grid_indices(self, grid_shape, count):
        return self._sample_unique_grid_indices(grid_shape, count)


class AdjacentPatchesB(_PatchSamplerB):
    def _sample_grid_indices(self, grid_shape, count):
        selected = [self._sample_grid_index(grid_shape)]
        selected_set = {selected[0]}
        frontier = {
            neighbor
            for neighbor in self._neighbors(selected[0], grid_shape)
            if neighbor not in selected_set
        }

        while len(selected) < count:
            assert frontier, "adjacent patch sampling lost connectivity frontier"
            frontier_list = sorted(frontier)
            next_idx = self.R.randint(len(frontier_list))
            grid_index = frontier_list[next_idx]
            frontier.remove(grid_index)
            selected.append(grid_index)
            selected_set.add(grid_index)
            for neighbor in self._neighbors(grid_index, grid_shape):
                if neighbor not in selected_set:
                    frontier.add(neighbor)

        return selected


class AddRandomNegativeIndicesB(RandomizableTransform):
    def __init__(self, key, n_negatives_per_positive, group_key):
        """
        add random negative sample indices for each sample.
        negatives are sampled from other samples in the same group.
        """
        RandomizableTransform.__init__(self)
        self.key = key
        self.n_negatives_per_positive = n_negatives_per_positive
        self.group_key = group_key
        assert (
            self.n_negatives_per_positive >= 1
        ), "n_negatives_per_positive must be >= 1"

    def random_negative_indices(self, indices):
        n = len(indices)
        assert self.n_negatives_per_positive < n, (
            f"n_negatives_per_positive must be < group size, got "
            f"{self.n_negatives_per_positive} for group size {n}"
        )

        indices_tensor = torch.as_tensor(indices, dtype=torch.long)
        negative_indices = torch.empty(
            (n, self.n_negatives_per_positive), dtype=torch.long
        )
        for i in range(n):
            candidate_positions = [j for j in range(n) if j != i]
            chosen_positions = self.R.choice(
                candidate_positions,
                size=self.n_negatives_per_positive,
                replace=False,
            )
            negative_indices[i] = indices_tensor[torch.as_tensor(chosen_positions)]

        return negative_indices

    def __call__(self, batch_list):
        groups = {}
        for i, sample in enumerate(batch_list):
            groups.setdefault(sample[self.group_key], []).append(i)

        for group_indices in groups.values():
            group_negative_indices = self.random_negative_indices(indices=group_indices)
            for local_i, global_i in enumerate(group_indices):
                batch_list[global_i][self.key] = group_negative_indices[local_i]

        return batch_list


class AddAllNegativeIndicesB:
    def __init__(self, key, group_key):
        """
        add every other sample in the same group as a negative for each sample.
        """
        self.key = key
        self.group_key = group_key

    def all_negative_indices(self, indices):
        n = len(indices)
        assert n > 1, "all negative construction requires group size > 1"

        indices_tensor = torch.as_tensor(indices, dtype=torch.long)
        negative_indices = torch.empty((n, n - 1), dtype=torch.long)
        for i in range(n):
            mask = torch.arange(n) != i
            negative_indices[i] = indices_tensor[mask]
        return negative_indices

    def __call__(self, batch_list):
        groups = {}
        for i, sample in enumerate(batch_list):
            groups.setdefault(sample[self.group_key], []).append(i)

        for group_indices in groups.values():
            group_negative_indices = self.all_negative_indices(indices=group_indices)
            for local_i, global_i in enumerate(group_indices):
                batch_list[global_i][self.key] = group_negative_indices[local_i]

        return batch_list


class AddDerangedNegativeIndicesB(RandomizableTransform):
    def __init__(self, key, group_key):
        """
        add one deranged negative index for each sample inside its group.
        every sample points to another sample, with no fixed points.
        """
        RandomizableTransform.__init__(self)
        self.key = key
        self.group_key = group_key

    def random_deranged_indices(self, indices):
        n = len(indices)
        assert n > 1, "deranged negative construction requires group size > 1"

        indices_tensor = torch.as_tensor(indices, dtype=torch.long)
        local_indices = torch.arange(n)
        while True:
            perm = torch.as_tensor(self.R.permutation(n))
            if not torch.any(local_indices == perm):
                return indices_tensor[perm].unsqueeze(1)

    def __call__(self, batch_list):
        groups = {}
        for i, sample in enumerate(batch_list):
            groups.setdefault(sample[self.group_key], []).append(i)

        for group_indices in groups.values():
            group_negative_indices = self.random_deranged_indices(indices=group_indices)
            for local_i, global_i in enumerate(group_indices):
                batch_list[global_i][self.key] = group_negative_indices[local_i]

        return batch_list


class SpacingB(MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        pixdim,
        spacing_key,
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        apply one fixed voxel spacing to every sample in the batch.
        records the chosen spacing under spacing_key.
        """
        MapTransform.__init__(self, keys, allow_missing_keys)
        LazyTransform.__init__(self, lazy=lazy)
        self.spacing_key = spacing_key
        self.pixdim = pixdim

        self.spacing_transform = Spacingd(
            keys=self.keys,
            pixdim=self.pixdim,
            mode=("trilinear",) * len(self.keys),
        )

    def __call__(self, batch_list, lazy=None):
        for i, sample in enumerate(batch_list):
            batch_list[i] = self.spacing_transform(
                sample, lazy=self.lazy if lazy is None else lazy
            )
            batch_list[i][self.spacing_key] = torch.as_tensor(
                self.pixdim, dtype=torch.float32
            )
        return batch_list


class RandomSpacingB(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        pixdim_choices,
        spacing_key,
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        sample one spacing independently for each sample in the batch.
        choices come from a discrete pixdim list.
        """
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self)
        LazyTransform.__init__(self, lazy=lazy)

        self.spacing_key = spacing_key
        self.pixdim_choices = [[float(v) for v in pixdim] for pixdim in pixdim_choices]
        self.spacing_transforms = None
        self.chosen_pixdims = None

    def randomize(self, batch_size, lazy=None):
        self.spacing_transforms = []
        self.chosen_pixdims = []
        for _ in range(batch_size):
            idx = self.R.randint(len(self.pixdim_choices))
            pixdim = self.pixdim_choices[idx]
            self.chosen_pixdims.append(pixdim)
            self.spacing_transforms.append(
                Spacingd(
                    keys=self.keys,
                    pixdim=pixdim,
                    mode=("trilinear",) * len(self.keys),
                    lazy=self.lazy if lazy is None else lazy,
                )
            )

    def __call__(self, batch_list, lazy=None):
        self.randomize(batch_size=len(batch_list), lazy=lazy)
        for i, sample in enumerate(batch_list):
            batch_list[i] = self.spacing_transforms[i](sample)
            batch_list[i][self.spacing_key] = torch.as_tensor(
                self.chosen_pixdims[i], dtype=torch.float32
            )
        return batch_list


class RandomSpacingGroupedB(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        group_key,
        pixdim_choices,
        spacing_key,
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        apply one random spacing per group of samples.
        """
        MapTransform.__init__(self, keys=keys, allow_missing_keys=allow_missing_keys)
        RandomizableTransform.__init__(self)
        LazyTransform.__init__(self, lazy=lazy)

        self.group_key = group_key
        self.spacing_key = spacing_key
        self.pixdim_choices = [[float(v) for v in pixdim] for pixdim in pixdim_choices]
        self.spacing_transforms = None
        self.spacing_values = None

    def randomize(self, batch_list, lazy=None):
        self.spacing_transforms = {}
        self.spacing_values = {}
        for i, sample in enumerate(batch_list):
            group_idx = sample[self.group_key]
            if group_idx in self.spacing_transforms:
                continue

            idx = self.R.randint(len(self.pixdim_choices))
            pixdim = self.pixdim_choices[idx]
            self.spacing_transforms[group_idx] = Spacingd(
                keys=self.keys,
                pixdim=pixdim,
                mode=("trilinear",) * len(self.keys),
                lazy=self.lazy if lazy is None else lazy,
            )
            self.spacing_values[group_idx] = pixdim

    def __call__(self, batch_list, lazy=None):
        self.randomize(batch_list, lazy=lazy)
        for i, sample in enumerate(batch_list):
            group_idx = sample[self.group_key]
            spacing_transform = self.spacing_transforms[group_idx]
            batch_list[i] = spacing_transform(sample)
            batch_list[i][self.spacing_key] = torch.as_tensor(
                self.spacing_values[group_idx], dtype=torch.float32
            )
        return batch_list


class RandomContinuousSpacingB(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        pixdim_min,
        pixdim_max,
        spacing_key,
        isotropic,
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        sample one continuous spacing independently for each sample.
        can sample isotropically or per axis from the configured range.
        """
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self)
        LazyTransform.__init__(self, lazy=lazy)

        self.spacing_key = spacing_key
        self.pixdim_min = [float(v) for v in pixdim_min]
        self.pixdim_max = [float(v) for v in pixdim_max]
        self.isotropic = isotropic
        self.spacing_transforms = None
        self.chosen_pixdims = None

        assert len(self.pixdim_min) == len(self.pixdim_max)
        assert all(low <= high for low, high in zip(self.pixdim_min, self.pixdim_max))
        if self.isotropic:
            assert len(set(self.pixdim_min)) == 1
            assert len(set(self.pixdim_max)) == 1

    def _sample_pixdim(self):
        if self.isotropic:
            pixdim = self.R.uniform(self.pixdim_min[0], self.pixdim_max[0])
            return [pixdim] * len(self.pixdim_min)

        return [
            self.R.uniform(low, high)
            for low, high in zip(self.pixdim_min, self.pixdim_max)
        ]

    def randomize(self, batch_size, lazy=None):
        self.spacing_transforms = []
        self.chosen_pixdims = []
        for _ in range(batch_size):
            pixdim = self._sample_pixdim()
            self.chosen_pixdims.append(pixdim)
            self.spacing_transforms.append(
                Spacingd(
                    keys=self.keys,
                    pixdim=pixdim,
                    mode=("trilinear",) * len(self.keys),
                    lazy=self.lazy if lazy is None else lazy,
                )
            )

    def __call__(self, batch_list, lazy=None):
        self.randomize(batch_size=len(batch_list), lazy=lazy)
        for i, sample in enumerate(batch_list):
            batch_list[i] = self.spacing_transforms[i](sample)
            batch_list[i][self.spacing_key] = torch.as_tensor(
                self.chosen_pixdims[i], dtype=torch.float32
            )
        return batch_list


class RandomContinuousSpacingGroupedB(RandomContinuousSpacingB):
    def __init__(self, keys, group_key, **kwargs):
        """
        sample one continuous spacing per group of samples.
        all samples with the same group_key value share the spacing.
        """
        super().__init__(keys=keys, **kwargs)
        self.group_key = group_key
        self.spacing_transforms = None
        self.spacing_values = None

    def randomize(self, batch_list, lazy=None):
        self.spacing_transforms = {}
        self.spacing_values = {}
        for sample in batch_list:
            group_idx = sample[self.group_key]
            if group_idx in self.spacing_transforms:
                continue

            pixdim = self._sample_pixdim()
            self.spacing_transforms[group_idx] = Spacingd(
                keys=self.keys,
                pixdim=pixdim,
                mode=("trilinear",) * len(self.keys),
                lazy=self.lazy if lazy is None else lazy,
            )
            self.spacing_values[group_idx] = pixdim

    def __call__(self, batch_list, lazy=None):
        self.randomize(batch_list=batch_list, lazy=lazy)
        for i, sample in enumerate(batch_list):
            group_idx = sample[self.group_key]
            batch_list[i] = self.spacing_transforms[group_idx](sample)
            batch_list[i][self.spacing_key] = torch.as_tensor(
                self.spacing_values[group_idx], dtype=torch.float32
            )
        return batch_list


class FixedDiscreteSpacingGroupedB(MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        group_key,
        pixdim_choices,
        spacing_key,
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        assign one fixed discrete spacing to each group in the batch.
        the batch must have exactly one group per pixdim choice.
        """
        MapTransform.__init__(self, keys, allow_missing_keys)
        LazyTransform.__init__(self, lazy=lazy)

        self.group_key = group_key
        self.spacing_key = spacing_key
        self.pixdim_choices = [[float(v) for v in pixdim] for pixdim in pixdim_choices]
        self.spacing_transforms = [
            Spacingd(
                keys=self.keys,
                pixdim=pixdim,
                mode=("trilinear",) * len(self.keys),
                lazy=self.lazy,
            )
            for pixdim in self.pixdim_choices
        ]

    def __call__(self, batch_list, lazy=None):
        group_indices = sorted({sample[self.group_key] for sample in batch_list})
        assert len(group_indices) == len(self.pixdim_choices), (
            f"validation spacing requires one group per pixdim choice, got "
            f"{len(group_indices)} groups and {len(self.pixdim_choices)} pixdims"
        )

        group_to_spacing_idx = {
            group_idx: spacing_idx for spacing_idx, group_idx in enumerate(group_indices)
        }
        for i, sample in enumerate(batch_list):
            spacing_idx = group_to_spacing_idx[sample[self.group_key]]
            spacing_transform = self.spacing_transforms[spacing_idx]
            batch_list[i] = spacing_transform(
                sample, lazy=self.lazy if lazy is None else lazy
            )
            batch_list[i][self.spacing_key] = torch.as_tensor(
                self.pixdim_choices[spacing_idx], dtype=torch.float32
            )
        return batch_list
