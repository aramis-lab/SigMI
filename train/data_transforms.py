import copy
from dataclasses import dataclass

import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import (
    Affine,
    AffineGrid,
    Affined,
    Spacingd,
    MapTransform,
    RandomizableTransform,
    LazyTransform,
    SpatialCropd,
)
from monai.utils.enums import PatchKeys
from monai_npy.nonlinear import (
    BSplineFreeFormDeformationd,
    evaluate_bspline_displacement,
)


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


@dataclass
class OneSidedDeformationParams:
    sigma: float
    key_idx: int
    apply_linear: bool
    apply_non_linear: bool
    rotate: tuple[float, float, float]
    scale: tuple[float, float, float]
    shear: tuple[float, float, float, float, float, float]
    translate: tuple[float, float, float]
    control_points: np.ndarray


@dataclass
class OverlapCheckedDeformation:
    params: OneSidedDeformationParams
    overlap: float


def _as_control_grid_shape(value):
    if isinstance(value, int):
        return (int(value), int(value), int(value))
    values = tuple(int(v) for v in value)
    assert len(values) == 3, f"n_control_points must have three values, got {values}"
    return values


def _sampled_grid(spatial_shape, stride):
    axes = []
    for axis_size in spatial_shape:
        if axis_size == 1:
            axes.append(np.zeros(1, dtype=np.float32))
            continue
        n_intervals = int(np.ceil((axis_size - 1) / stride))
        axes.append(
            np.linspace(
                0.0,
                axis_size - 1,
                n_intervals + 1,
                dtype=np.float32,
            )
        )
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=0)
    return coords.reshape(3, -1)


def _monai_affine_matrix(spatial_shape, params):
    """build the exact centered pull affine used by monai."""
    affine_grid = AffineGrid(
        rotate_params=params.rotate,
        shear_params=params.shear,
        translate_params=params.translate,
        scale_params=params.scale,
        lazy=True,
    )
    _, affine = affine_grid(spatial_size=spatial_shape, lazy=True)
    return np.asarray(
        Affine.compute_w_affine(
            spatial_rank=3,
            mat=affine,
            img_size=spatial_shape,
            sp_size=spatial_shape,
        ),
        dtype=np.float32,
    )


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


class RandOneSidedPairDeformationd(
    RandomizableTransform,
    MapTransform,
    LazyTransform,
):
    def __init__(
        self,
        keys,
        sigma_min,
        sigma_max,
        schedule,
        affine_enabled,
        rotation_enabled,
        rotation_sigma_multiplier,
        scaling_enabled,
        scaling_sigma_multiplier,
        shear_enabled,
        shear_sigma_multiplier,
        translation_enabled,
        translation_sigma_multiplier,
        non_linear_enabled,
        non_linear_sigma_multiplier,
        control_grid_shape,
        mode,
        padding_mode,
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        sample a nonzero deformation and apply it to one side of a pair.
        sigma is drawn once per pair, then affine and ffd params share it.
        """
        RandomizableTransform.__init__(self)
        MapTransform.__init__(self, keys, allow_missing_keys)
        LazyTransform.__init__(self, lazy=lazy)

        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.schedule = str(schedule)
        self.affine_enabled = bool(affine_enabled)
        self.rotation_enabled = bool(rotation_enabled)
        self.rotation_sigma_multiplier = float(rotation_sigma_multiplier)
        self.scaling_enabled = bool(scaling_enabled)
        self.scaling_sigma_multiplier = float(scaling_sigma_multiplier)
        self.shear_enabled = bool(shear_enabled)
        self.shear_sigma_multiplier = float(shear_sigma_multiplier)
        self.translation_enabled = bool(translation_enabled)
        self.translation_sigma_multiplier = float(translation_sigma_multiplier)
        self.non_linear_enabled = bool(non_linear_enabled)
        self.non_linear_sigma_multiplier = float(non_linear_sigma_multiplier)
        self.control_grid_shape = _as_control_grid_shape(control_grid_shape)
        self.mode = mode
        self.padding_mode = padding_mode

        assert len(self.keys) == 2, (
            f"one-sided pair deformation expects exactly two keys, got {self.keys}"
        )
        assert self.sigma_min > 0.0, "sigma_min must be > 0 for smooth sampling"
        assert self.sigma_max >= self.sigma_min, (
            f"sigma_max must be >= sigma_min, got {self.sigma_max} < {self.sigma_min}"
        )
        assert self.schedule in ["log_uniform", "uniform"], (
            f"unsupported deformation sigma schedule {self.schedule}"
        )
        assert all(v >= 4 for v in self.control_grid_shape), (
            "cubic B-spline sampling requires at least four control points per axis"
        )

    def _spatial_shape(self, sample):
        shapes = []
        for key in self.keys:
            value = sample[key]
            if isinstance(value, MetaTensor):
                shape = tuple(int(v) for v in value.peek_pending_shape())
            else:
                shape = tuple(int(v) for v in value.shape[1:])
            assert len(shape) == 3, (
                f"deformation augmentation expects 3D image shape, got {shape}"
            )
            shapes.append(shape)

        assert shapes[0] == shapes[1], (
            f"deformation augmentation requires matching pair shapes, got {shapes}"
        )
        return shapes[0]

    def _sample_sigma(self):
        if self.schedule == "uniform":
            return float(self.R.uniform(self.sigma_min, self.sigma_max))

        log_min = np.log(self.sigma_min)
        log_max = np.log(self.sigma_max)
        return float(np.exp(self.R.uniform(log_min, log_max)))

    def _sample_one_params(self, sigma, key_idx):
        if sigma == 0.0:
            return OneSidedDeformationParams(
                sigma=sigma,
                key_idx=key_idx,
                apply_linear=False,
                apply_non_linear=False,
                rotate=(0.0, 0.0, 0.0),
                scale=(1.0, 1.0, 1.0),
                shear=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                translate=(0.0, 0.0, 0.0),
                control_points=np.zeros((3, *self.control_grid_shape), dtype=np.float32),
            )

        rotate_width = self.rotation_sigma_multiplier * sigma
        scale_width = self.scaling_sigma_multiplier * sigma
        shear_width = self.shear_sigma_multiplier * sigma
        translate_width = self.translation_sigma_multiplier * sigma
        non_linear_width = self.non_linear_sigma_multiplier * sigma
        apply_linear = (
            self.affine_enabled
            and (
                (self.rotation_enabled and rotate_width > 0.0)
                or (self.scaling_enabled and scale_width > 0.0)
                or (self.shear_enabled and shear_width > 0.0)
                or (self.translation_enabled and translate_width > 0.0)
            )
        )
        apply_non_linear = self.non_linear_enabled and non_linear_width > 0.0

        rotate = (
            tuple(float(v) for v in self.R.uniform(-rotate_width, rotate_width, 3))
            if self.affine_enabled and self.rotation_enabled
            else (0.0, 0.0, 0.0)
        )
        scale = (
            tuple(float(v) for v in self.R.uniform(1.0 - scale_width, 1.0 + scale_width, 3))
            if self.affine_enabled and self.scaling_enabled
            else (1.0, 1.0, 1.0)
        )
        shear = (
            tuple(float(v) for v in self.R.uniform(-shear_width, shear_width, 6))
            if self.affine_enabled and self.shear_enabled
            else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        )
        translate = (
            tuple(float(v) for v in self.R.uniform(-translate_width, translate_width, 3))
            if self.affine_enabled and self.translation_enabled
            else (0.0, 0.0, 0.0)
        )
        control_points = (
            self.R.normal(
                loc=0.0,
                scale=non_linear_width,
                size=(3, *self.control_grid_shape),
            ).astype(np.float32)
            if apply_non_linear
            else np.zeros((3, *self.control_grid_shape), dtype=np.float32)
        )
        params = OneSidedDeformationParams(
            sigma=sigma,
            key_idx=key_idx,
            apply_linear=apply_linear,
            apply_non_linear=apply_non_linear,
            rotate=rotate,
            scale=scale,
            shear=shear,
            translate=translate,
            control_points=control_points,
        )
        return params

    def sample_deformation_params(self):
        sigma = self._sample_sigma()
        key_idx = int(self.R.randint(len(self.keys)))
        return self._sample_one_params(sigma=sigma, key_idx=key_idx)

    def apply_deformation(self, data, params, lazy=None):
        if not params.apply_linear and not params.apply_non_linear:
            return dict(data)

        key = self.keys[params.key_idx]
        lazy_ = self.lazy if lazy is None else lazy
        d = dict(data)
        if params.apply_linear:
            affine = Affined(
                keys=[key],
                rotate_params=params.rotate,
                scale_params=params.scale,
                shear_params=params.shear,
                translate_params=params.translate,
                mode=self.mode,
                padding_mode=self.padding_mode,
                allow_missing_keys=self.allow_missing_keys,
                lazy=lazy_,
            )
            d = affine(d, lazy=lazy_)
        if params.apply_non_linear:
            nonlinear = BSplineFreeFormDeformationd(
                keys=[key],
                control_points=params.control_points,
                mode=self.mode,
                padding_mode=self.padding_mode,
                allow_missing_keys=self.allow_missing_keys,
                lazy=lazy_,
            )
            d = nonlinear(d, lazy=lazy_)
        return d

    def _apply_with_metadata(self, data, params, lazy=None):
        d = dict(data)
        d["deform_sigma"] = torch.as_tensor(params.sigma, dtype=torch.float32)
        d["deform_key_idx"] = torch.as_tensor(params.key_idx, dtype=torch.long)
        if params.sigma == 0.0:
            return d
        return self.apply_deformation(d, params, lazy=lazy)

    def __call__(self, data, lazy=None):
        d = dict(data)
        self._spatial_shape(d)
        params = self.sample_deformation_params()
        return self._apply_with_metadata(d, params, lazy=lazy)


class RandAugmentedJointd(RandOneSidedPairDeformationd):
    def __init__(
        self,
        *,
        alpha,
        overlap_threshold,
        overlap_grid_stride,
        max_resample_attempts,
        **deformation_kwargs,
    ):
        """
        add optional zero deformation and overlap-qualified retries.
        retries keep the sampled sigma and deformed side fixed.
        """
        super().__init__(**deformation_kwargs)
        self.alpha = float(alpha)
        self.overlap_threshold = float(overlap_threshold)
        self.overlap_grid_stride = int(overlap_grid_stride)
        self.max_resample_attempts = int(max_resample_attempts)

        assert 0.0 <= self.alpha <= 1.0, (
            f"alpha must be in [0, 1], got {self.alpha}"
        )
        assert 0.0 <= self.overlap_threshold <= 1.0, (
            f"overlap_threshold must be in [0, 1], got {self.overlap_threshold}"
        )
        assert self.overlap_grid_stride >= 1, "overlap_grid_stride must be >= 1"
        assert self.max_resample_attempts >= 1, (
            "max_resample_attempts must be >= 1"
        )

    def _sample_sigma(self):
        if self.R.rand() < self.alpha:
            return 0.0
        return super()._sample_sigma()

    def sample_deformation_attempts(self, spatial_shape):
        sigma = self._sample_sigma()
        key_idx = int(self.R.randint(len(self.keys)))
        attempts = []
        for _ in range(self.max_resample_attempts):
            params = self._sample_one_params(
                sigma=sigma,
                key_idx=key_idx,
            )
            attempt = OverlapCheckedDeformation(
                params=params,
                overlap=self.deformation_overlap(
                    spatial_shape=spatial_shape,
                    params=params,
                ),
            )
            attempts.append(attempt)
            if attempt.overlap >= self.overlap_threshold:
                return attempt, attempts, False
        return None, attempts, True

    def deformation_overlap(self, spatial_shape, params):
        coords = _sampled_grid(
            spatial_shape=spatial_shape,
            stride=self.overlap_grid_stride,
        )
        if params.apply_non_linear:
            displacement = evaluate_bspline_displacement(
                control_points=params.control_points,
                spatial_shape=spatial_shape,
                coords=coords,
            )
        else:
            displacement = np.zeros_like(coords)
        deformed = coords + displacement
        if params.apply_linear:
            affine = _monai_affine_matrix(
                spatial_shape=spatial_shape,
                params=params,
            )
            homogeneous = np.concatenate(
                [deformed, np.ones((1, deformed.shape[1]), dtype=np.float32)],
                axis=0,
            )
            deformed = (affine @ homogeneous)[:3]

        upper = (
            np.asarray(spatial_shape, dtype=np.float32).reshape(3, 1) - 1.0
        )
        inside = np.logical_and(deformed >= 0.0, deformed <= upper).all(axis=0)
        return float(inside.mean())

    def __call__(self, data, lazy=None):
        d = dict(data)
        spatial_shape = self._spatial_shape(d)
        attempt, tried_attempts, failed = self.sample_deformation_attempts(
            spatial_shape
        )
        tried_overlaps = [attempt.overlap for attempt in tried_attempts]
        n_attempts = len(tried_attempts)
        mean_tried_overlap = float(np.mean(tried_overlaps))
        if attempt is None:
            d["deform_sigma"] = torch.as_tensor(0.0, dtype=torch.float32)
            d["deform_key_idx"] = torch.as_tensor(-1, dtype=torch.long)
            d["deform_overlap"] = torch.as_tensor(0.0, dtype=torch.float32)
            d["deform_n_attempts"] = torch.as_tensor(n_attempts, dtype=torch.float32)
            d["deform_failed"] = torch.as_tensor(1.0, dtype=torch.float32)
            d["deform_mean_tried_overlap"] = torch.as_tensor(
                mean_tried_overlap,
                dtype=torch.float32,
            )
            return d

        params = attempt.params
        d = self._apply_with_metadata(d, params, lazy=lazy)
        d["deform_overlap"] = torch.as_tensor(attempt.overlap, dtype=torch.float32)
        d["deform_n_attempts"] = torch.as_tensor(n_attempts, dtype=torch.float32)
        d["deform_failed"] = torch.as_tensor(float(failed), dtype=torch.float32)
        d["deform_mean_tried_overlap"] = torch.as_tensor(
            mean_tried_overlap,
            dtype=torch.float32,
        )
        return d


class AddDeformedNegativeCopiesB:
    def __init__(
        self,
        n_copies_per_positive,
        pair_label_key="is_positive_pair",
    ):
        """
        append tagged copies of every positive pair in a batch.
        originals stay first so their precomputed negative indices remain valid.
        """
        self.n_copies_per_positive = int(n_copies_per_positive)
        self.pair_label_key = pair_label_key
        assert self.n_copies_per_positive >= 0, (
            "n_copies_per_positive must be >= 0"
        )

    def __call__(self, batch_list):
        originals = list(batch_list)
        for sample in originals:
            sample[self.pair_label_key] = True

        copies = []
        for sample in originals:
            for _ in range(self.n_copies_per_positive):
                copied = _copy_patch_sample(sample)
                copied[self.pair_label_key] = False
                copies.append(copied)
        return originals + copies


class RandDeformedNegativePaird(RandOneSidedPairDeformationd):
    def __init__(
        self,
        *,
        pair_label_key="is_positive_pair",
        **deformation_kwargs,
    ):
        """
        deform only tagged negative copies and require a nonzero deformation.
        """
        super().__init__(**deformation_kwargs)
        self.pair_label_key = pair_label_key

    def __call__(self, data, lazy=None):
        is_positive_pair = bool(data[self.pair_label_key])
        if is_positive_pair:
            d = dict(data)
            d["deform_sigma"] = torch.as_tensor(0.0, dtype=torch.float32)
            d["deform_key_idx"] = torch.as_tensor(-1, dtype=torch.long)
            return d

        d = super().__call__(data, lazy=lazy)
        assert d["deform_sigma"].item() > 0.0, (
            "deformed negative pair sampling must produce a deformation"
        )
        return d


class _PatchSamplerB(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        patch_size,
        count,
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
        self.patch_id_key = patch_id_key
        self.patch_location_key = patch_location_key
        self._offset_grid_cache = {}

        assert self.count >= 1, "patching.count must be >= 1"
        assert len(self.patch_size) == 3, "patching expects 3D patch_size"
        assert all(v > 0 for v in self.patch_size), "patch_size values must be > 0"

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

    def _count_for_shape(self, spatial_shape):
        """
        use as many non-overlapping patches as fit, capped by count.
        undersized axes contribute one cell because the patch is padded later.
        """
        max_grid_shape = tuple(
            max(1, axis_size // patch_axis_size)
            for axis_size, patch_axis_size in zip(spatial_shape, self.patch_size)
        )
        return min(self.count, int(np.prod(max_grid_shape)))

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
            count = self._count_for_shape(spatial_shape)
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
        padding_mode,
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
        self.padding_mode = padding_mode

        self.spacing_transform = Spacingd(
            keys=self.keys,
            pixdim=self.pixdim,
            mode=("trilinear",) * len(self.keys),
            padding_mode=(self.padding_mode,) * len(self.keys),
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


class OriginalSpacingB(MapTransform):
    def __init__(
        self,
        keys,
        spacing_key,
        allow_missing_keys: bool = False,
    ):
        """
        keep each sample at its original voxel spacing.
        records the unchanged spacing without adding a resampling operation.
        """
        super().__init__(keys, allow_missing_keys)
        self.spacing_key = spacing_key

    def __call__(self, batch_list):
        for sample in batch_list:
            spacings = [
                sample[key].pixdim[:3].to(dtype=torch.float32) for key in self.keys
            ]
            for spacing in spacings[1:]:
                assert torch.equal(spacing, spacings[0]), (
                    f"original spacing must match across {self.keys}, got {spacings}"
                )
            sample[self.spacing_key] = spacings[0]
        return batch_list


class RandomSpacingB(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        pixdim_choices,
        spacing_key,
        padding_mode,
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
        self.padding_mode = padding_mode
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
                    padding_mode=(self.padding_mode,) * len(self.keys),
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
        padding_mode,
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
        self.padding_mode = padding_mode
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
                padding_mode=(self.padding_mode,) * len(self.keys),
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
        distribution,
        padding_mode,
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
        self.padding_mode = padding_mode
        self.pixdim_min = [float(v) for v in pixdim_min]
        self.pixdim_max = [float(v) for v in pixdim_max]
        self.isotropic = isotropic
        self.distribution = str(distribution)
        self.spacing_transforms = None
        self.chosen_pixdims = None

        assert len(self.pixdim_min) == len(self.pixdim_max)
        assert all(low <= high for low, high in zip(self.pixdim_min, self.pixdim_max))
        assert self.distribution in ["uniform", "log_uniform"], (
            f"unsupported spacing distribution {self.distribution}"
        )
        if self.distribution == "log_uniform":
            assert all(low > 0.0 for low in self.pixdim_min), (
                "log-uniform spacing requires positive lower bounds"
            )
        if self.isotropic:
            assert len(set(self.pixdim_min)) == 1
            assert len(set(self.pixdim_max)) == 1

    def _sample_pixdim(self):
        sample_bounds = list(zip(self.pixdim_min, self.pixdim_max))
        if self.distribution == "log_uniform":
            sample_bounds = [
                (np.log(low), np.log(high)) for low, high in sample_bounds
            ]

        if self.isotropic:
            pixdim = self.R.uniform(*sample_bounds[0])
            if self.distribution == "log_uniform":
                pixdim = np.exp(pixdim)
            return [pixdim] * len(self.pixdim_min)

        pixdim = [self.R.uniform(low, high) for low, high in sample_bounds]
        if self.distribution == "log_uniform":
            pixdim = [np.exp(value) for value in pixdim]
        return pixdim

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
                    padding_mode=(self.padding_mode,) * len(self.keys),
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
                padding_mode=(self.padding_mode,) * len(self.keys),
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
        padding_mode,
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
        self.padding_mode = padding_mode
        self.pixdim_choices = [[float(v) for v in pixdim] for pixdim in pixdim_choices]
        self.spacing_transforms = [
            Spacingd(
                keys=self.keys,
                pixdim=pixdim,
                mode=("trilinear",) * len(self.keys),
                padding_mode=(self.padding_mode,) * len(self.keys),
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
