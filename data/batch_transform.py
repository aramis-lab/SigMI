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

        # All workers in the same epoch share the same shuffle seed so the
        # flat list is identical in every worker.
        if wi is None:
            self._iter_count += 1
            epoch_seed = self._iter_count
        else:
            # PyTorch seeds worker w as base + epoch*num_workers + w; subtracting w
            # gives a shared epoch-level seed.
            epoch_seed = torch.initial_seed() - worker_id

        # --- epoch prep (lazy, no I/O) ---
        n = len(self._base_dataset)
        g = torch.Generator()
        g.manual_seed(epoch_seed)
        perm = torch.randperm(n, generator=g).tolist()

        planned = []
        n_complete = (n // self._base_batch_size) * self._base_batch_size
        for batch_idx, start in enumerate(range(0, n_complete, self._base_batch_size)):
            batch = [self._base_dataset[j] for j in perm[start : start + self._base_batch_size]]

            if self.pre_transform is not None:
                batch = [self.pre_transform(s) for s in batch]

            if self.batch_transform is not None:
                # Deterministic seed per batch so all workers produce the same plan.
                # Required for partner_discdep (same spacing must be applied to both
                # partners) and for consistent derangement assignments.
                batch_seed = (epoch_seed + batch_idx * 2654435761) & 0xFFFFFFFF
                self.batch_transform.set_random_state(seed=int(batch_seed))
                batch = self.batch_transform(batch)

            planned.extend(batch)

        # --- per-sample post (lazy resolution in workers) ---
        # Each worker yields every num_workers-th item starting at worker_id.
        # DataLoader round-robin interleaving reconstructs the flat list in order,
        # so DataLoader batches align exactly with the pre-planned batches.
        with ScipyLazyBackend() if self.scipy_lazy else nullcontext():
            for i in range(worker_id, len(planned), num_workers):
                sample = planned[i]
                if self.post_transform is not None:
                    sample = self.post_transform(sample)
                yield sample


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
