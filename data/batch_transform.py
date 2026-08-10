from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial

from monai.data import MetaTensor
from torch.utils.data import Dataset, default_collate

from monai_npy.backend import ScipyLazyBackend


@dataclass(frozen=True)
class SpacingBatchIndex:
    index: int
    spacing: tuple[float, float, float]


class BatchTransformCompose:
    """
    we need this because the monai one resolves lazy transforms at end of compose
    """

    def __init__(self, transforms):
        self.transforms = list(transforms)
        self.lazy = None

    def __call__(self, batch_list):
        for transform in self.transforms:
            batch_list = transform(batch_list)
        return batch_list

    def set_random_state(self, seed=None, state=None):
        for transform in self.transforms:
            if hasattr(transform, "set_random_state"):
                transform.set_random_state(seed=seed, state=state)
        return self


def _count_npy_accesses(batch_list):
    counts = {}
    for sample in batch_list:
        for value in sample.values():
            if isinstance(value, MetaTensor) and "_npy_path" in value.meta:
                npy_path = value.meta["_npy_path"]
                counts[npy_path] = counts.get(npy_path, 0) + 1
    return counts


def collate(
    batch_list,
    batch_transform,
    post_transform,
    scipy_lazy,
    resolve_io,
):
    if batch_transform is not None:
        batch_list = batch_transform(batch_list)

    cache_counts = _count_npy_accesses(batch_list)
    context = (
        ScipyLazyBackend(resolve_io=resolve_io, cache_counts=cache_counts)
        if scipy_lazy
        else nullcontext()
    )
    with context:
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
        resolve_io: str = "slab",
    ):
        """
        wraps a base dataset with optional pre, batch, and post transforms.
        batch and post run inside the dataloader worker collate_fn, so each worker
        builds one full lazy-resolved batch independently.
        """
        self.base_dataset = base_dataset
        self.pre_transform = pre_transform
        self.batch_transform = batch_transform
        self.post_transform = post_transform
        self.scipy_lazy = scipy_lazy
        self.resolve_io = resolve_io

    def __getitem__(self, index):
        sample = self.base_dataset[index]
        if self.pre_transform is not None:
            with (
                ScipyLazyBackend(resolve_io=self.resolve_io)
                if self.scipy_lazy
                else nullcontext()
            ):
                sample = self.pre_transform(sample)
        return sample

    def __len__(self):
        return len(self.base_dataset)

    def get_collate_fn(self):
        return partial(
            collate,
            batch_transform=self.batch_transform,
            post_transform=self.post_transform,
            scipy_lazy=self.scipy_lazy,
            resolve_io=self.resolve_io,
        )


class SpacingBatchTransformDataset(BatchTransformDataset):
    def __init__(self, *args, spacing_request_key, **kwargs):
        """accept sampler requests carrying one batch-level target spacing."""
        super().__init__(*args, **kwargs)
        self.spacing_request_key = spacing_request_key

    def __getitem__(self, request):
        assert isinstance(request, SpacingBatchIndex), (
            f"expected SpacingBatchIndex, got {type(request)}"
        )
        sample = super().__getitem__(request.index)
        sample[self.spacing_request_key] = request.spacing
        return sample
