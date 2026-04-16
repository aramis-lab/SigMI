from contextlib import nullcontext
from functools import partial

from monai.data import MetaTensor
from torch.utils.data import Dataset, default_collate

from monai_npy.backend import ScipyLazyBackend
from monai_npy.dataset import NpyLazyRef


def collate(batch_list, batch_transform, post_transform, scipy_lazy):
    # Reconstruct mmap-backed MetaTensors from lazy refs in the main process.
    # Workers sent NpyLazyRefs (few KB each); to_metatensor() opens the mmap
    # here so the ScipyLazyBackend partial-read path fires correctly during
    # batch transforms instead of paging in the full volume via IPC.
    batch_list = [
        {k: v.to_metatensor() if isinstance(v, NpyLazyRef) else v for k, v in s.items()}
        for s in batch_list
    ]
    with ScipyLazyBackend() if scipy_lazy else nullcontext():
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
        scipy_lazy: bool = False,
    ):
        """
        pre: applied in __getitem__ (per sample, in DataLoader workers).
             When pre_transform is None and the base dataset returns mmap-backed
             MetaTensors (NpyPersistentDataset), workers return lightweight
             NpyLazyRefs (~KB) instead of full volumes (~400 MB).  The collate_fn
             unwraps them in the main process so ScipyLazyBackend can do partial
             reads — no full-volume IPC overhead.
        batch: applied in collate_fn (on list of samples, main process).
        post: applied in collate_fn after batch transform (per sample, main process).
        """
        self.base_dataset = base_dataset

        self.pre_transform = pre_transform
        self.batch_transform = batch_transform
        self.post_transform = post_transform
        self.scipy_lazy = scipy_lazy

    def __getitem__(self, index):
        sample = self.base_dataset[index]
        if self.pre_transform is not None:
            with ScipyLazyBackend() if self.scipy_lazy else nullcontext():
                sample = self.pre_transform(sample)
            return sample
        # No pre_transform: wrap eligible MetaTensors as NpyLazyRefs so that
        # DataLoader IPC transfers ~KB instead of ~400 MB per sample.
        return {
            k: NpyLazyRef.from_metatensor(v)
            if isinstance(v, MetaTensor) and "_npy_path" in v.meta
            else v
            for k, v in sample.items()
        }

    def __len__(self):
        return len(self.base_dataset)

    def get_collate_fn(self):
        return partial(
            collate,
            batch_transform=self.batch_transform,
            post_transform=self.post_transform,
            scipy_lazy=self.scipy_lazy,
        )
