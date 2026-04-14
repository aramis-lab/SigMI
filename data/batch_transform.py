from contextlib import nullcontext
from functools import partial

from torch.utils.data import Dataset, default_collate

from monai_npy.backend import ScipyLazyBackend


def collate(batch_list, batch_transform, post_transform, memmap_backend, scipy_interp_order: int = 1):
    with ScipyLazyBackend(interp_order=scipy_interp_order) if memmap_backend else nullcontext():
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
        memmap_backend: bool = False,
        scipy_interp_order: int = 1,
    ):
        """
        pre: applied in base dataset __getitem__ (per sample)
        batch: applied in collate_fn (on list of samples in batch)
        post: applied in collate_fn after batch transform (per sample)

        note that each dataloader worker will hold a batch list of samples after
        pre in RAM, so try to patch full scans in pre or use the memmap backend
        """
        self.base_dataset = base_dataset

        self.pre_transform = pre_transform
        self.batch_transform = batch_transform
        self.post_transform = post_transform
        self.memmap_backend = memmap_backend
        self.scipy_interp_order = scipy_interp_order

    def __getitem__(self, index):
        sample = self.base_dataset[index]
        if self.pre_transform is not None:
            with ScipyLazyBackend(interp_order=self.scipy_interp_order) if self.memmap_backend else nullcontext():
                sample = self.pre_transform(sample)
        return sample

    def __len__(self):
        return len(self.base_dataset)

    def get_collate_fn(self):
        return partial(
            collate,
            batch_transform=self.batch_transform,
            post_transform=self.post_transform,
            memmap_backend=self.memmap_backend,
            scipy_interp_order=self.scipy_interp_order,
        )
