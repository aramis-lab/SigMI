from functools import partial

import torch
from torch.utils.data import Dataset, default_collate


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


class AddDerangementPartnersBd:
    def __init__(self, key):
        """
        Each sample of the batch is assigned the index of another sample, such
        that the indices are deranged (no sample can be paired with itself).
        """
        self.key = key

    def __call__(self, batch_list):
        batch_size = len(batch_list)
        indices = torch.arange(batch_size)
        while True:
            deranged_indices = torch.randperm(batch_size)
            if not torch.any(indices == deranged_indices):
                break
        for i in range(batch_size):
            batch_list[i][self.key] = deranged_indices[i].item()
        return batch_list
