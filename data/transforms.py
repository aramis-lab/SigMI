import torch
from monai.transforms import (
    Spacingd,
    MapTransform,
    RandomizableTransform,
    LazyTransform,
)


class AddRandomDerangementIndexB(RandomizableTransform):
    def __init__(self, key):
        """
        add entry to each sample such that
        key -> index of a different sample
        """
        RandomizableTransform.__init__(self)
        self.key = key
        self.deranged_indices = None

    def randomize(self, batch_size):
        assert batch_size > 1, "derangement requires batch size > 1"
        indices = torch.arange(batch_size)
        while True:
            deranged_indices = torch.as_tensor(self.R.permutation(batch_size))
            if not torch.any(indices == deranged_indices):
                self.deranged_indices = deranged_indices
                return

    def __call__(self, batch_list):
        batch_size = len(batch_list)
        self.randomize(batch_size)

        for i in range(batch_size):
            batch_list[i][self.key] = self.deranged_indices[i].item()
        return batch_list


class AddRandomPartnerIndexB(RandomizableTransform):
    def __init__(self, key):
        """
        add entry to each sample such that
        key -> index of a partnered sample
        (a points to b => b points to a)
        """
        RandomizableTransform.__init__(self)
        self.key = key
        self.pairs = None

    def randomize(self, batch_size):
        assert batch_size % 2 == 0, "pairing requires even batch size"
        indices = torch.as_tensor(self.R.permutation(batch_size))
        self.pairs = indices.view(-1, 2)

    def __call__(self, batch_list):
        batch_size = len(batch_list)
        self.randomize(batch_size)
        for pair in self.pairs:
            batch_list[pair[0]][self.key] = pair[1].item()
            batch_list[pair[1]][self.key] = pair[0].item()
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
            mode=("bilinear",) * len(self.keys),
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
                    mode=("bilinear",) * len(self.keys),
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
                mode=("bilinear",) * len(self.keys),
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
