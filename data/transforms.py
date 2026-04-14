import torch
from monai.transforms import (
    Spacingd,
    MapTransform,
    RandomizableTransform,
    LazyTransform,
)


class DuplicateSamplesB:
    def __init__(self, repeats: int, key: str):
        assert repeats >= 1, "repeats must be >= 1"
        self.repeats = repeats
        self.key = key

    def __call__(self, batch_list):
        if self.repeats == 1:
            return batch_list

        return [
            {**sample, self.key: patch_idx}
            for sample in batch_list
            for patch_idx in range(self.repeats)
        ]


class AddRandomDerangementIndexB(RandomizableTransform):
    def __init__(self, key, group_key=None):
        """
        add entry to each sample such that
        key -> index of a different sample.
        when group_key is set, derange within each group
        """
        RandomizableTransform.__init__(self)
        self.key = key
        self.group_key = group_key

    def random_derangement_indices(self, indices):
        n = len(indices)
        assert n > 1, "derangement requires batch size > 1"

        indices_tensor = torch.as_tensor(indices, dtype=torch.long)
        local_indices = torch.arange(n)
        while True:
            perm = torch.as_tensor(self.R.permutation(n))
            if not torch.any(local_indices == perm):
                return indices_tensor[perm]

    def __call__(self, batch_list):
        batch_size = len(batch_list)

        if self.group_key is None:
            deranged_indices = self.random_derangement_indices(
                indices=list(range(batch_size))
            )
            for i in range(batch_size):
                batch_list[i][self.key] = deranged_indices[i].item()
            return batch_list

        # group batch indices by configured group key
        groups = {}
        for i, sample in enumerate(batch_list):
            groups.setdefault(sample[self.group_key], []).append(i)

        for group_indices in groups.values():
            n = len(group_indices)
            assert n > 1, f"grouped derangement requires group size > 1, got {n}"
            group_deranged_indices = self.random_derangement_indices(
                indices=group_indices
            )
            for local_i, global_i in enumerate(group_indices):
                batch_list[global_i][self.key] = group_deranged_indices[local_i].item()

        return batch_list


class AddRandomPartnerIndexB(RandomizableTransform):
    def __init__(self, key, group_key=None):
        """
        add entry to each sample such that
        key -> index of a partnered sample
        (a points to b => b points to a).
        when group_key is set, partner within each group
        """
        RandomizableTransform.__init__(self)
        self.key = key
        self.group_key = group_key

    def random_partner_indices(self, indices):
        n = len(indices)
        assert n % 2 == 0, "pairing requires even batch size"

        indices_tensor = torch.as_tensor(indices, dtype=torch.long)
        perm = torch.as_tensor(self.R.permutation(n))
        partners = torch.empty(n, dtype=torch.long)

        for i in range(0, n, 2):
            a_pos = perm[i].item()
            b_pos = perm[i + 1].item()
            partners[a_pos] = indices_tensor[b_pos]
            partners[b_pos] = indices_tensor[a_pos]

        return partners

    def __call__(self, batch_list):
        batch_size = len(batch_list)

        if self.group_key is None:
            partner_indices = self.random_partner_indices(
                indices=list(range(batch_size))
            )
            for i in range(batch_size):
                batch_list[i][self.key] = partner_indices[i].item()
            return batch_list

        # group batch indices by configured group key
        groups = {}
        for i, sample in enumerate(batch_list):
            groups.setdefault(sample[self.group_key], []).append(i)

        for group_indices in groups.values():
            n = len(group_indices)
            assert n % 2 == 0, f"grouped partnering requires even group size, got {n}"
            group_partner_indices = self.random_partner_indices(indices=group_indices)
            for local_i, global_i in enumerate(group_indices):
                batch_list[global_i][self.key] = group_partner_indices[local_i].item()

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


class RandomSpacingPartneredB(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        partner_key,
        pixdim_choices,
        spacing_key,
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        apply random spacing per pair of samples
        """
        MapTransform.__init__(self, keys=keys, allow_missing_keys=allow_missing_keys)
        RandomizableTransform.__init__(self)
        LazyTransform.__init__(self, lazy=lazy)

        self.partner_key = partner_key
        self.spacing_key = spacing_key
        self.pixdim_choices = [[float(v) for v in pixdim] for pixdim in pixdim_choices]
        self.spacing_transforms = None
        self.spacing_values = None

    def randomize(self, batch_list, lazy=None):
        self.spacing_transforms = {}
        self.spacing_values = {}
        for i, sample in enumerate(batch_list):
            partner_idx = sample[self.partner_key]
            leader_idx = min(i, partner_idx)
            if leader_idx in self.spacing_transforms:
                continue

            idx = self.R.randint(len(self.pixdim_choices))
            pixdim = self.pixdim_choices[idx]
            self.spacing_transforms[leader_idx] = Spacingd(
                keys=self.keys,
                pixdim=pixdim,
                mode=("trilinear",) * len(self.keys),
                lazy=self.lazy if lazy is None else lazy,
            )
            self.spacing_values[leader_idx] = pixdim

    def __call__(self, batch_list, lazy=None):
        self.randomize(batch_list, lazy=lazy)
        for i, sample in enumerate(batch_list):
            partner_idx = sample[self.partner_key]
            leader_idx = min(i, partner_idx)
            spacing_transform = self.spacing_transforms[leader_idx]
            batch_list[i] = spacing_transform(sample)
            batch_list[i][self.spacing_key] = torch.as_tensor(
                self.spacing_values[leader_idx], dtype=torch.float32
            )
        return batch_list
