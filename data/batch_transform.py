from functools import partial

import torch
from torch.utils.data import Dataset, default_collate
from monai.transforms import (
    Spacingd,
    MapTransform,
    RandomizableTransform,
    LazyTransform,
)


def collate(batch_list, batch_transform, post_transform):
    if batch_transform is not None:
        batch_list = batch_transform(batch_list)
    if post_transform is not None:
        batch_list = [post_transform(sample) for sample in batch_list]
    return default_collate(batch_list)


class BatchTransformDataset(Dataset):
    def __init__(
        self,
        base_dataset,
        pre_transform,
        batch_transform,
        post_transform,
    ):
        self.base_dataset = base_dataset

        self.pre_transform = pre_transform
        self.batch_transform = batch_transform
        self.post_transform = post_transform

    def __getitem__(self, index):
        sample = self.base_dataset[index]
        if self.pre_transform is not None:
            sample = self.pre_transform(sample)
        return sample

    def __len__(self):
        return len(self.base_dataset)

    def get_collate_fn(self):
        return partial(
            collate,
            batch_transform=self.batch_transform,
            post_transform=self.post_transform,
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


class RandomSpacingPartneredB(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        partner_key,
        pixdim_choices,
        allow_missing_keys: bool = False,
        lazy: bool = True,
    ):
        """
        apply random spacing per pair of samples
        """
        MapTransform.__init__(self, keys=keys, allow_missing_keys=allow_missing_keys)
        RandomizableTransform.__init__(self)
        LazyTransform.__init__(self, lazy=lazy)

        self.partner_key = partner_key
        self.pixdim_choices = pixdim_choices
        self.spacing_transforms = None

    def randomize(self, batch_list, lazy=None):
        self.spacing_transforms = {}
        for i, sample in enumerate(batch_list):
            partner_idx = sample[self.partner_key]
            leader_idx = min(i, partner_idx)
            if leader_idx in self.spacing_transforms:
                continue

            idx = self.R.randint(len(self.pixdim_choices))
            self.spacing_transforms[leader_idx] = Spacingd(
                keys=self.keys,
                pixdim=self.pixdim_choices[idx],
                mode=("bilinear",) * len(self.keys),
                lazy=self.lazy if lazy is None else lazy,
            )

    def __call__(self, batch_list, lazy=None):
        self.randomize(batch_list, lazy=lazy)
        for i, sample in enumerate(batch_list):
            partner_idx = sample[self.partner_key]
            leader_idx = min(i, partner_idx)
            spacing_transform = self.spacing_transforms[leader_idx]
            batch_list[i] = spacing_transform(sample)
        return batch_list
