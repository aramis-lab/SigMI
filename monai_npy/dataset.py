"""
NpyPersistentDataset: drop-in replacement for monai.data.PersistentDataset that
stores each cached sample's array data as .npy files instead of a single
torch-pickled .pt file.

Layout on disk for a sample with hash H and image keys ["c1", "c2"]:
  {cache_dir}/H__c1.npy      — float32 array, C-contiguous, shape [1, D, H, W]
  {cache_dir}/H__c2.npy
  {cache_dir}/H.meta.pt      — torch-pickled dict with MetaTensor metadata and
                                all non-tensor values; written last (acts as sentinel)

On load, each .npy file is opened with mmap_mode='r': this creates a virtual
address-space mapping (zero physical RAM until accessed) so that full-volume
tensors can be passed through the lazy transform pipeline without any disk I/O.
Actual data is read only when the lazy transforms are materialised at collate
time — and only for the crop region that is actually needed.  The ScipyLazyBackend
in monai_npy.backend intercepts that moment and performs one contiguous Lustre
read covering just the needed z-slab, avoiding the page-fault storm that would
otherwise occur with mmap on a network filesystem.

The offset to the start of the raw data inside each .npy file is stored in
mt.meta['_npy_header_size'] (computed as file_size − array_nbytes) and the
path in mt.meta['_npy_path'] so the backend can perform the targeted read.
"""

from __future__ import annotations

import shutil
import tempfile
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from monai.data.dataset import PersistentDataset
from monai.data.meta_tensor import MetaTensor
from monai.data.utils import pickle_hashing

_SENTINEL_SUFFIX = ".meta.pt"
_KEY_SEP = "__"  # separator between hash and key name in .npy filenames


def _tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Return a C-contiguous float32 numpy array from a tensor (no-copy when possible)."""
    arr = t.detach().cpu().numpy()
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr.astype(np.float32, copy=False)


def _save_sample(base: Path, item: dict) -> None:
    """
    Save all arrays as .npy and all metadata as a single .meta.pt file.

    Written to a temp directory first; files are then moved atomically so that
    a partially-written cache entry is never mistaken for a complete one.
    (The .meta.pt sentinel is the last file moved.)
    """
    meta: dict = {}
    npy_buffers: dict[str, np.ndarray] = {}

    for key, val in item.items():
        if isinstance(val, MetaTensor):
            arr = _tensor_to_numpy(val.as_tensor())
            npy_buffers[key] = arr
            meta[f"{key}{_KEY_SEP}affine"] = val.affine
            meta[f"{key}{_KEY_SEP}applied"] = val.applied_operations
            meta[f"{key}{_KEY_SEP}is_metatensor"] = True
        elif isinstance(val, torch.Tensor):
            arr = _tensor_to_numpy(val)
            npy_buffers[key] = arr
            meta[f"{key}{_KEY_SEP}is_metatensor"] = False
        else:
            # strings, ints, lists, etc.
            meta[key] = val

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # write .npy files
        for key, arr in npy_buffers.items():
            np.save(tmp / f"{base.name}{_KEY_SEP}{key}.npy", arr)

        # write sentinel last
        torch.save(meta, tmp / (base.name + _SENTINEL_SUFFIX))

        # atomic move: npy files first, then sentinel
        npy_keys = list(npy_buffers.keys())
        for key in npy_keys:
            src = tmp / f"{base.name}{_KEY_SEP}{key}.npy"
            dst = base.parent / src.name
            if src.is_file() and not dst.is_file():
                try:
                    shutil.move(str(src), dst)
                except FileExistsError:
                    pass
        sentinel_src = tmp / (base.name + _SENTINEL_SUFFIX)
        sentinel_dst = base.parent / sentinel_src.name
        if sentinel_src.is_file() and not sentinel_dst.is_file():
            try:
                shutil.move(str(sentinel_src), sentinel_dst)
            except FileExistsError:
                pass


def _load_sample(base: Path) -> dict:
    """
    Load a cached sample.

    Array data is opened with mmap_mode='r' (virtual mapping, zero physical RAM).
    For MetaTensors with the standard [1, D, H, W] C-contiguous layout the path
    and data offset are stored in mt.meta so ScipyLazyBackend can later perform
    one targeted z-slab read instead of triggering page faults.
    """
    meta: dict = torch.load(base.parent / (base.name + _SENTINEL_SUFFIX), weights_only=False)

    item: dict = {}
    for key, val in meta.items():
        # skip internal metadata keys (they're handled per-tensor below)
        if _KEY_SEP in key:
            continue
        item[key] = val

    # find all .npy files belonging to this hash
    for npy_path in base.parent.glob(f"{base.name}{_KEY_SEP}*.npy"):
        # extract the original key from the filename
        suffix = npy_path.stem[len(base.name) + len(_KEY_SEP):]
        key = suffix

        with warnings.catch_warnings():
            # torch.from_numpy warns about non-writable arrays from read-only memmaps;
            # that is intentional — transforms only read from these tensors.
            warnings.simplefilter("ignore", UserWarning)
            mmap = np.load(npy_path, mmap_mode="r")  # virtual mapping, no I/O yet
            tensor = torch.from_numpy(mmap)

        is_metatensor = meta.get(f"{key}{_KEY_SEP}is_metatensor", False)
        if is_metatensor:
            affine = meta.get(f"{key}{_KEY_SEP}affine", torch.eye(4, dtype=torch.float64))
            applied = meta.get(f"{key}{_KEY_SEP}applied", [])
            mt = MetaTensor(tensor, affine=affine)
            mt.applied_operations = applied
            # Store file location for ScipyLazyBackend's targeted partial read.
            # Only valid for C-contiguous single-channel volumes [1, D, H, W].
            if mmap.flags["C_CONTIGUOUS"] and mmap.ndim == 4 and mmap.shape[0] == 1:
                mt.meta["_npy_path"] = str(npy_path)
                # header_size = file_size − data_size (no header parsing needed)
                mt.meta["_npy_header_size"] = npy_path.stat().st_size - mmap.nbytes
            item[key] = mt
        else:
            item[key] = tensor

    return item


class NpyLazyRef:
    """
    Lightweight IPC-safe proxy for a mmap-backed MetaTensor.

    Workers in BatchTransformDataset return NpyLazyRefs from __getitem__ instead
    of full-volume MetaTensors, cutting the DataLoader worker→main-process IPC
    payload from ~400 MB to ~few KB per sample.

    The main-process collate_fn calls to_metatensor() to reconstruct a zero-RAM
    mmap-backed MetaTensor before applying batch transforms.  At that point
    ScipyLazyBackend can perform partial reads via _read_npy_zslab.

    Only created for eligible tensors (C-contiguous [1,D,H,W] float32 with
    _npy_path in meta), i.e. exactly those that benefit from the partial-read path.
    """

    __slots__ = ("npy_path", "header_size", "shape", "affine", "applied_ops", "extra_meta")

    def __init__(
        self,
        npy_path: str,
        header_size: int,
        shape: tuple,
        affine: torch.Tensor,
        applied_ops: list,
        extra_meta: dict,
    ) -> None:
        self.npy_path = npy_path
        self.header_size = header_size
        self.shape = shape
        self.affine = affine
        self.applied_ops = applied_ops
        self.extra_meta = extra_meta

    @classmethod
    def from_metatensor(cls, mt: MetaTensor) -> "NpyLazyRef":
        """Create from a mmap-backed MetaTensor that has _npy_path in meta."""
        return cls(
            npy_path=str(mt.meta["_npy_path"]),
            header_size=int(mt.meta["_npy_header_size"]),
            shape=tuple(mt.shape),
            affine=mt.affine.clone(),
            applied_ops=list(mt.applied_operations),
            extra_meta=dict(mt.meta),
        )

    def to_metatensor(self) -> MetaTensor:
        """Reconstruct the mmap-backed MetaTensor.  No I/O until the tensor is accessed."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mmap = np.load(self.npy_path, mmap_mode="r")
        mt = MetaTensor(torch.from_numpy(mmap), affine=self.affine)
        mt.applied_operations = self.applied_ops
        mt.meta.update(self.extra_meta)
        return mt


class NpyPersistentDataset(PersistentDataset):
    """
    Drop-in replacement for ``monai.data.PersistentDataset`` that caches array
    data as memory-mappable ``.npy`` files.

    All constructor arguments are identical to ``PersistentDataset``.  The
    ``weights_only`` and ``pickle_module`` arguments are accepted for API
    compatibility but are not used (the .meta.pt sidecar always uses
    ``weights_only=False``).

    The ``cache_dir`` layout is different from PersistentDataset (which writes
    ``{hash}.pt``); existing ``.pt`` caches are not re-used — point to a new
    directory or delete the old one.
    """

    def _cachecheck(self, item_transformed: dict) -> dict:
        hashfile_base = None
        if self.cache_dir is not None:
            data_item_md5 = self.hash_func(item_transformed).decode("utf-8")
            data_item_md5 += self.transform_hash
            hashfile_base = Path(self.cache_dir) / data_item_md5
            sentinel = hashfile_base.parent / (hashfile_base.name + _SENTINEL_SUFFIX)

            if sentinel.is_file():
                try:
                    return _load_sample(hashfile_base)
                except Exception as e:
                    warnings.warn(
                        f"Failed to load npy cache entry {hashfile_base}: {e}. Recomputing."
                    )
                    # clean up partial/corrupt entry
                    for f in hashfile_base.parent.glob(f"{hashfile_base.name}*"):
                        f.unlink(missing_ok=True)

        _item = self._pre_transform(deepcopy(item_transformed))

        if hashfile_base is None:
            return _item

        try:
            _save_sample(hashfile_base, _item)
        except PermissionError:
            pass

        return _item
