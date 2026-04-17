from contextlib import nullcontext

import torch
from torch.utils.data import Dataset, IterableDataset

from monai_npy.backend import ScipyLazyBackend


class BatchTransformDataset(IterableDataset):
    def __init__(
        self,
        base_dataset,
        base_batch_size: int,
        pre_transform,
        batch_transform,
        post_transform,
        scipy_lazy: bool = False,
    ):
        self._base_dataset = base_dataset
        self._base_batch_size = base_batch_size
        self.pre_transform = pre_transform
        self.batch_transform = batch_transform
        self.post_transform = post_transform
        self.scipy_lazy = scipy_lazy
        self._iter_count = 0

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        worker_id = wi.id if wi else 0
        num_workers = wi.num_workers if wi else 1

        # Shared epoch seed so the shuffle + per-batch seeds are identical in
        # every worker (even though each worker only handles its own batches).
        if wi is None:
            self._iter_count += 1
            epoch_seed = self._iter_count
        else:
            # PyTorch seeds worker w as base + worker_id; subtracting it
            # gives the per-epoch base seed shared across workers.
            epoch_seed = torch.initial_seed() - worker_id

        n = len(self._base_dataset)
        g = torch.Generator()
        g.manual_seed(epoch_seed)
        perm = torch.randperm(n, generator=g).tolist()

        n_complete = (n // self._base_batch_size) * self._base_batch_size
        n_batches = n_complete // self._base_batch_size

        # PyTorch's DataLoader dispatches batch-size many fake indices to one
        # worker at a time and collates the result there, then cycles to the
        # next worker round-robin. So each DataLoader batch must come from a
        # single worker. We partition planned batches across workers: worker w
        # handles batch indices [w, w + num_workers, w + 2*num_workers, ...].
        # Memory is bounded to one planned batch per worker; I/O for base
        # samples is split across workers (no duplication).
        with ScipyLazyBackend() if self.scipy_lazy else nullcontext():
            for batch_idx in range(worker_id, n_batches, num_workers):
                start = batch_idx * self._base_batch_size
                batch = [
                    self._base_dataset[j]
                    for j in perm[start : start + self._base_batch_size]
                ]

                if self.pre_transform is not None:
                    batch = [self.pre_transform(s) for s in batch]

                if self.batch_transform is not None:
                    # Deterministic seed per batch index (independent of
                    # worker) so the derangement / partnered-spacing plan
                    # depends only on the global batch position.
                    batch_seed = (epoch_seed + batch_idx * 2654435761) & 0xFFFFFFFF
                    self.batch_transform.set_random_state(seed=int(batch_seed))
                    batch = self.batch_transform(batch)

                for sample in batch:
                    if self.post_transform is not None:
                        sample = self.post_transform(sample)
                    yield sample

                # Drop refs so the batch's mmap handles / pending-op lists /
                # dict overhead can be freed before the next batch is built.
                del batch


class SampleTransformDataset(Dataset):
    """Map-style dataset with per-sample transform. Used for CBR (no batch transforms)."""

    def __init__(self, base_dataset, transform, scipy_lazy: bool = False):
        self._base_dataset = base_dataset
        self.transform = transform
        self.scipy_lazy = scipy_lazy

    def __getitem__(self, index):
        sample = self._base_dataset[index]
        with ScipyLazyBackend() if self.scipy_lazy else nullcontext():
            return self.transform(sample)

    def __len__(self):
        return len(self._base_dataset)
