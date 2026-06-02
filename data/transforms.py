import copy

import torch
from monai.data import MetaTensor
from monai.transforms import (
    Spacingd,
    MapTransform,
    RandomizableTransform,
    LazyTransform,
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


class DuplicateSamplesB:
    def __init__(self, repeats: int, key: str):
        """
        duplicate every sample in a batch a fixed number of times.
        writes the duplicate index into key, used for patch ids.
        """
        assert repeats >= 1, "repeats must be >= 1"
        self.repeats = repeats
        self.key = key

    def __call__(self, batch_list):
        if self.repeats == 1:
            return batch_list

        duplicated = []
        for sample in batch_list:
            for patch_idx in range(self.repeats):
                patch_sample = _copy_patch_sample(sample)
                patch_sample[self.key] = patch_idx
                duplicated.append(patch_sample)
        return duplicated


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
        assert self.group_size > 1, "group size must be > 1"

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
