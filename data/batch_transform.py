from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from functools import partial

import torch
from monai.data import MetaTensor
from monai.transforms import Compose, RandomizableTransform
from torch.utils.data import Dataset, default_collate

from monai_npy.backend import ScipyLazyBackend


@dataclass(frozen=True)
class SpacingBatchIndex:
    index: int
    variant_index: int
    spacing: tuple[float, float, float]


class ApplySampleTransformsB:
    """apply one ordinary sample-transform sequence across a batch list."""

    def __init__(self, transforms):
        self.transforms = list(transforms)
        self.transform = Compose(self.transforms, lazy=None)
        self.lazy = None

    def __call__(self, batch_list):
        return [self.transform(sample) for sample in batch_list]

    def set_random_state(self, seed=None, state=None):
        self.transform.set_random_state(seed=seed, state=state)
        return self


class BatchTransformCompose:
    """
    we need this because the monai one resolves lazy transforms at end of compose
    """

    def __init__(self, transforms):
        self.transforms = list(transforms)
        self.lazy = None

    def __call__(self, batch_list, sample_transform_context=None):
        with ExitStack() as stack:
            sample_context_open = False
            for transform in self.transforms:
                if (
                    isinstance(transform, ApplySampleTransformsB)
                    and sample_transform_context is not None
                    and not sample_context_open
                ):
                    stack.enter_context(sample_transform_context(batch_list))
                    sample_context_open = True
                batch_list = transform(batch_list)
        return batch_list

    def set_random_state(self, seed=None, state=None):
        for transform in self.transforms:
            if hasattr(transform, "set_random_state"):
                transform.set_random_state(seed=seed, state=state)
        return self


class AddDerangementPartnerIndicesB(RandomizableTransform):
    """assign one no-fixed-point partner index inside each group."""

    def __init__(self, group_key, partner_index_key):
        super().__init__()
        self.group_key = group_key
        self.partner_index_key = partner_index_key

    def random_derangement(self, indices):
        n_samples = len(indices)
        assert n_samples > 1, "derangement requires at least two samples per group"
        local_indices = list(range(n_samples))
        while True:
            permutation = self.R.permutation(n_samples).tolist()
            if all(
                index != partner
                for index, partner in zip(local_indices, permutation)
            ):
                return [indices[position] for position in permutation]

    def __call__(self, batch_list):
        groups = {}
        for index, sample in enumerate(batch_list):
            groups.setdefault(sample[self.group_key], []).append(index)

        partner_indices = {}
        for group_indices in groups.values():
            if len(group_indices) == 1:
                partner_indices[group_indices[0]] = group_indices[0]
                continue
            derangement = self.random_derangement(group_indices)
            partner_indices.update(dict(zip(group_indices, derangement)))

        for index, sample in enumerate(batch_list):
            sample[self.partner_index_key] = torch.as_tensor(
                partner_indices[index],
                dtype=torch.long,
            )
        return batch_list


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
    def sample_transform_context(samples):
        return (
            ScipyLazyBackend(
                resolve_io=resolve_io,
                cache_counts=_count_npy_accesses(samples),
            )
            if scipy_lazy
            else nullcontext()
        )

    if batch_transform is not None:
        if isinstance(batch_transform, BatchTransformCompose):
            batch_list = batch_transform(
                batch_list,
                sample_transform_context=sample_transform_context,
            )
        else:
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
        batch and post run inside the dataloader worker collate function.
        """
        self.base_dataset = base_dataset
        self.pre_transform = pre_transform
        self.batch_transform = batch_transform
        self.post_transform = post_transform
        self.scipy_lazy = scipy_lazy
        self.resolve_io = resolve_io

    def _apply_pre_transform(self, sample):
        if self.pre_transform is not None:
            with (
                ScipyLazyBackend(resolve_io=self.resolve_io)
                if self.scipy_lazy
                else nullcontext()
            ):
                sample = self.pre_transform(sample)
        return sample

    def __getitem__(self, index):
        return self._apply_pre_transform(self.base_dataset[index])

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
        sample = self.base_dataset.get_variant(
            index=request.index,
            variant_index=request.variant_index,
        )
        sample = self._apply_pre_transform(sample)
        sample[self.spacing_request_key] = request.spacing
        return sample
