import math

import numpy as np
import torch
from monai.data.utils import compute_shape_offset, zoom_affine
from torch.utils.data import Sampler

from data.batch_transform import SpacingBatchIndex


def resampled_spatial_shape(geometry, spacing):
    """calculate the exact output shape used by monai spacing."""
    spatial_size = np.asarray(geometry["spatial_size"], dtype=np.int64)
    affine = np.asarray(geometry["affine"], dtype=np.float64)
    output_affine = zoom_affine(
        affine,
        np.asarray(spacing, dtype=np.float64),
        diagonal=False,
    )
    output_shape, _ = compute_shape_offset(
        spatial_size,
        affine,
        output_affine,
        scale_extent=False,
    )
    return tuple(int(value) for value in output_shape)


def patch_capacity(geometry, spacing, patch_size, patch_count):
    """count non-overlapping patches available after resampling."""
    output_shape = resampled_spatial_shape(geometry, spacing)
    grid_shape = [
        max(1, axis_size // patch_axis_size)
        for axis_size, patch_axis_size in zip(output_shape, patch_size)
    ]
    return min(int(patch_count), math.prod(grid_shape))


def original_spacing(geometry):
    """return canonical voxel sizes without scheduling a resample."""
    affine = np.asarray(geometry["affine"], dtype=np.float64)
    return tuple(float(value) for value in np.linalg.norm(affine[:3, :3], axis=0))


def original_patch_capacity(geometry, patch_size, patch_count):
    """count patches directly on one canonical native-resolution volume."""
    grid_shape = [
        max(1, axis_size // patch_axis_size)
        for axis_size, patch_axis_size in zip(
            geometry["spatial_size"],
            patch_size,
        )
    ]
    return min(int(patch_count), math.prod(grid_shape))


class _SpacingAwareBatchIterator:
    def __init__(self, sampler, plan):
        self.sampler = sampler
        self.plan = plan
        self.position = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.position == len(self.plan):
            self.sampler.plan_consumed = True
            raise StopIteration
        batch = self.plan[self.position]
        self.position += 1
        return batch

    def state_dict(self):
        return {
            "plan": self.plan,
            "position": self.position,
            "generator_state": self.sampler.generator.get_state(),
        }

    def load_state_dict(self, state_dict):
        self.plan = state_dict["plan"]
        self.position = state_dict["position"]
        self.sampler.plan = self.plan
        self.sampler.plan_consumed = False
        self.sampler.generator.set_state(state_dict["generator_state"])


class SpacingAwareBatchSampler(Sampler):
    def __init__(
        self,
        variant_geometries,
        variant_schedule,
        spacing_mode,
        discrete_spacings=None,
        const_spacing=(1.0, 1.0, 1.0),
        continuous_spacing_min=(1.0, 1.0, 1.0),
        continuous_spacing_max=(1.0, 1.0, 1.0),
        continuous_isotropic=True,
        continuous_distribution="uniform",
        patch_size=None,
        patch_count=None,
        target_patch_count=None,
        generator=None,
        spacing_schedule="random",
    ):
        """plan variable source batches that always fill one microbatch.

        random scheduling draws a spacing per source pair; round_robin keeps
        validation batches at one discrete spacing each.
        """
        self.variant_geometries = [
            list(geometries) for geometries in variant_geometries
        ]
        self.variant_schedule = str(variant_schedule)
        self.spacing_mode = str(spacing_mode)
        self.discrete_spacings = [
            tuple(float(value) for value in spacing)
            for spacing in (discrete_spacings or [])
        ]
        self.const_spacing = tuple(float(value) for value in const_spacing)
        self.continuous_spacing_min = torch.as_tensor(
            continuous_spacing_min,
            dtype=torch.float64,
        )
        self.continuous_spacing_max = torch.as_tensor(
            continuous_spacing_max,
            dtype=torch.float64,
        )
        self.continuous_isotropic = bool(continuous_isotropic)
        self.continuous_distribution = str(continuous_distribution)
        self.patch_size = tuple(int(value) for value in patch_size)
        self.patch_count = int(patch_count)
        self.target_patch_count = int(target_patch_count)
        self.generator = generator
        self.spacing_schedule = str(spacing_schedule)
        self.plan = None
        self.plan_consumed = False
        self.fixed_capacity_cache = {}

        assert self.variant_geometries, (
            "spacing-aware batching requires dataset geometry"
        )
        assert all(self.variant_geometries), (
            "each logical sample requires at least one variant geometry"
        )
        assert self.variant_schedule in ["random", "fixed"], (
            f"unsupported variant schedule {self.variant_schedule}"
        )
        self.fixed_variant_indices = (
            None
            if self.variant_schedule == "random"
            else [
                self._sample_variant_index(index)
                for index in range(len(self.variant_geometries))
            ]
        )
        assert self.spacing_mode in ["original", "const", "disc", "cont"], (
            f"unsupported spacing-aware batching mode {self.spacing_mode}"
        )
        assert self.spacing_schedule in ["random", "round_robin"], (
            f"unsupported spacing schedule {self.spacing_schedule}"
        )
        assert len(self.patch_size) == 3, "spacing-aware batching expects 3D patches"
        assert len(self.const_spacing) == 3, "constant spacing must have three values"
        assert self.continuous_spacing_min.shape == (3,), (
            "continuous spacing minimum must have three values"
        )
        assert self.continuous_spacing_max.shape == (3,), (
            "continuous spacing maximum must have three values"
        )
        if self.spacing_schedule == "round_robin":
            assert self.spacing_mode == "disc", (
                "round-robin scheduling cycles through the discrete spacings"
            )
        if self.spacing_mode == "disc":
            assert self.discrete_spacings, "discrete spacing choices must not be empty"
            assert all(len(spacing) == 3 for spacing in self.discrete_spacings), (
                "each discrete spacing must have three values"
            )
        assert self.patch_count < self.target_patch_count, (
            "spacing-aware batching requires at least two source volumes per "
            "microbatch"
        )
        assert self.continuous_distribution in ["uniform", "log_uniform"], (
            f"unsupported spacing distribution {self.continuous_distribution}"
        )
        assert torch.all(
            self.continuous_spacing_min <= self.continuous_spacing_max
        ), "continuous spacing minimum must not exceed maximum"
        if self.continuous_distribution == "log_uniform":
            assert torch.all(self.continuous_spacing_min > 0.0), (
                "log-uniform spacing requires positive lower bounds"
            )
        if self.continuous_isotropic:
            assert torch.all(
                self.continuous_spacing_min == self.continuous_spacing_min[0]
            ), "isotropic spacing requires equal minimum bounds"
            assert torch.all(
                self.continuous_spacing_max == self.continuous_spacing_max[0]
            ), "isotropic spacing requires equal maximum bounds"

    def _sample_spacing(self):
        assert self.spacing_mode != "original", (
            "original spacing is determined separately for each source volume"
        )
        if self.spacing_mode == "const":
            return self.const_spacing
        if self.spacing_mode == "disc":
            index = int(
                torch.randint(
                    len(self.discrete_spacings),
                    size=(),
                    generator=self.generator,
                ).item()
            )
            return self.discrete_spacings[index]

        low = self.continuous_spacing_min
        high = self.continuous_spacing_max
        if self.continuous_distribution == "log_uniform":
            low = torch.log(low)
            high = torch.log(high)
        sample_shape = (1,) if self.continuous_isotropic else low.shape
        unit = torch.rand(
            sample_shape,
            dtype=torch.float64,
            generator=self.generator,
        )
        if self.continuous_isotropic:
            sampled = low[0] + unit[0] * (high[0] - low[0])
            values = sampled.repeat(len(low))
        else:
            values = low + unit * (high - low)
        if self.continuous_distribution == "log_uniform":
            values = torch.exp(values)
        return tuple(float(value) for value in values.tolist())

    def _next_batch_spacing(self, batch_index):
        if self.spacing_mode == "original":
            return None
        if self.spacing_schedule == "round_robin":
            return self.discrete_spacings[
                batch_index % len(self.discrete_spacings)
            ]
        return self._sample_spacing()

    def _sample_variant_index(self, index):
        return int(
            torch.randint(
                len(self.variant_geometries[index]),
                size=(),
                generator=self.generator,
            ).item()
        )

    def _variant_index(self, index):
        if self.fixed_variant_indices is not None:
            return self.fixed_variant_indices[index]
        return self._sample_variant_index(index)

    def _geometry_key(self, geometry):
        return (
            tuple(geometry["spatial_size"]),
            tuple(np.asarray(geometry["affine"]).reshape(-1).tolist()),
        )

    def _build_plan(self):
        if self.spacing_schedule == "round_robin":
            order = list(range(len(self.variant_geometries)))
        else:
            order = torch.randperm(
                len(self.variant_geometries),
                generator=self.generator,
            ).tolist()
        batches = []
        position = 0
        batch_index = 0
        while position < len(order):
            batch_spacing = (
                self._next_batch_spacing(batch_index)
                if self.spacing_schedule == "round_robin" else None
            )
            batch_index += 1
            batch = []
            available_patches = 0
            capacity_cache = (
                {}
                if self.spacing_mode == "cont"
                else self.fixed_capacity_cache
            )
            while (
                available_patches < self.target_patch_count
                and position < len(order)
            ):
                index = order[position]
                position += 1
                variant_index = self._variant_index(index)
                geometry = self.variant_geometries[index][variant_index]
                if self.spacing_mode == "original":
                    spacing = original_spacing(geometry)
                elif self.spacing_schedule == "round_robin":
                    spacing = batch_spacing
                else:
                    spacing = self._sample_spacing()
                batch.append(
                    SpacingBatchIndex(
                        index=index,
                        variant_index=variant_index,
                        spacing=spacing,
                    )
                )
                cache_key = (self._geometry_key(geometry), spacing)
                if cache_key not in capacity_cache:
                    if self.spacing_mode == "original":
                        capacity_cache[cache_key] = original_patch_capacity(
                            geometry=geometry,
                            patch_size=self.patch_size,
                            patch_count=self.patch_count,
                        )
                    else:
                        capacity_cache[cache_key] = patch_capacity(
                            geometry=geometry,
                            spacing=spacing,
                            patch_size=self.patch_size,
                            patch_count=self.patch_count,
                        )
                available_patches += capacity_cache[cache_key]
            if available_patches < self.target_patch_count:
                break
            batches.append(batch)
        return batches

    def _plan_for_iteration(self):
        if self.plan is None or self.plan_consumed:
            self.plan = self._build_plan()
            self.plan_consumed = False
        return self.plan

    def __iter__(self):
        return _SpacingAwareBatchIterator(
            sampler=self,
            plan=self._plan_for_iteration(),
        )

    # Intentionally unsized: plan lengths vary between iterations. Lightning
    # otherwise freezes the first length as an epoch limit and can leave longer
    # plans partially consumed, causing the same plan to be reused indefinitely.
