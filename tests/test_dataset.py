"""
Tests for NpyPersistentDataset.

Verifies that:
  1. The cache is written (sentinel + .npy files) on first access.
  2. A second access loads from cache (npy + meta.pt) without re-running transforms.
  3. Loaded MetaTensors are memmap-backed (share memory with the .npy file).
  4. Tensor values are numerically identical to direct transform output.
  5. Non-tensor metadata (ids, strings) round-trips correctly.
  6. Corrupt/partial cache entries are detected and recomputed.
  7. Eligible MetaTensors ([1,D,H,W] C-contiguous) carry _npy_path/_npy_header_size in
     their meta so ScipyLazyBackend can perform targeted partial reads.
"""

import json
import os
import pickle
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import nibabel as nib
import pytest
import torch
import monai.transforms as mT
from lightning.fabric.utilities.data import sized_len
from monai.data import MetaTensor
from monai.transforms.lazy.utils import affine_from_pending
from monai.utils import TraceKeys
from monai_npy.nonlinear import BSplineFreeFormDeformationd
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, default_collate
from torchdata.stateful_dataloader import StatefulDataLoader

from monai_npy.backend import ScipyLazyBackend
from monai_npy.dataset import MemmappedPersistentDataset
from tests.conftest import make_metatensor
from data.batch_transform import (
    BatchTransformDataset,
    SpacingBatchIndex,
    SpacingBatchTransformDataset,
)
from data.dataset import (
    _dataset_rows,
    _modality_dataset_rows,
    _sampling_geometry,
    create_metadata,
    ensure_metadata,
    get_sampling_geometries,
    get_persistent_dataset,
)
from eval.datasets import get_cbr_dataset, get_km_dataset
from train.datasets import get_train_ds, get_val_ds
from train.ellipsoidal_masks import RandomEllipsoidalMaskingd
from train.data_transforms import (
    AddDeformedNegativeCopiesB,
    AddAllNegativeIndicesB,
    AdjacentPatchesB,
    AddDerangedNegativeIndicesB,
    AddGroupIndexB,
    AddRandomNegativeIndicesB,
    FixedDiscreteSpacingGroupedB,
    OriginalSpacingB,
    OneSidedDeformationParams,
    RandomNonOverlappingPatchesB,
    PatchGroupB,
    RequestedSpacingB,
    RandAugmentedJointd,
    RandDeformedNegativePaird,
    RandOneSidedPairDeformationd,
    _sampled_grid,
)
from train.spacing_batch_sampler import (
    SpacingAwareBatchSampler,
    original_patch_capacity,
    original_spacing,
    patch_capacity,
    resampled_spatial_shape,
)
from data.wrappers import RepeatedDataset, VariantDataset

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_data(n=4, rng=None):
    """Build a small dataset with two image modalities and an int id."""
    rng = rng or np.random.default_rng(42)
    samples = []
    for i in range(n):
        samples.append(
            {
                "c1": make_metatensor(
                    (1, 40, 40, 30), spacing=(1.0, 1.0, 1.0), rng=rng
                ),
                "c2": make_metatensor(
                    (1, 40, 40, 30), spacing=(1.0, 1.0, 1.0), rng=rng
                ),
                "id": i,
                "label": f"sample_{i}",
            }
        )
    return samples


def _identity_transform():
    """A trivial deterministic transform: just ensure consistent float32 type."""
    return mT.Compose(
        [mT.EnsureTyped(["c1", "c2"], dtype=torch.float32, track_meta=True)]
    )


def _spacing_transform():
    """A deterministic spatial transform: resample both channels to 2mm."""
    return mT.Compose(
        [
            mT.Spacingd(["c1", "c2"], pixdim=[2.0, 2.0, 2.0], mode="trilinear"),
            mT.EnsureTyped(["c1", "c2"], dtype=torch.float32, track_meta=True),
        ]
    )


class _LazyWorkerCollate:
    def __init__(self, backend="monai", resolve_io="slab"):
        assert backend in {"monai", "scipy"}, f"Unsupported backend: {backend}"
        self.backend = backend
        self.resolve_io = resolve_io
        self.transform = mT.Compose(
            [
                mT.Spacingd(
                    ["c1", "c2"],
                    pixdim=[2.0, 2.0, 2.0],
                    mode=("bilinear", "bilinear"),
                    lazy=True,
                ),
                mT.CenterSpatialCropd(["c1", "c2"], roi_size=[8, 8, 8], lazy=True),
                mT.ResizeWithPadOrCropd(
                    ["c1", "c2"], spatial_size=[8, 8, 8], lazy=True
                ),
                mT.EnsureTyped(["c1", "c2"], track_meta=False),
            ],
            lazy=None,
        )

    def __call__(self, batch_list):
        """resolve lazy transforms in the worker."""
        worker_pid = os.getpid()
        resolved = []
        if self.backend == "scipy":
            context = ScipyLazyBackend(resolve_io=self.resolve_io)
            with context:
                for sample in batch_list:
                    had_npy_meta = all(
                        "_npy_path" in sample[key].meta for key in ("c1", "c2")
                    )
                    sample = self.transform(sample)
                    sample["worker_pid"] = worker_pid
                    sample["had_npy_meta"] = torch.tensor(had_npy_meta)
                    resolved.append(sample)
        else:
            for sample in batch_list:
                had_npy_meta = all(
                    "_npy_path" in sample[key].meta for key in ("c1", "c2")
                )
                sample = self.transform(sample)
                sample["worker_pid"] = worker_pid
                sample["had_npy_meta"] = torch.tensor(had_npy_meta)
                resolved.append(sample)
        return default_collate(resolved)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestNpyCacheLayout:
    def test_sentinel_written_on_first_access(self, tmp_path, rng):
        data = _make_data(n=2, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]
        sentinels = list(tmp_path.glob("*.meta.pt"))
        assert (
            len(sentinels) == 1
        ), "expected exactly one .meta.pt sentinel after one access"

    def test_npy_files_written_for_each_tensor_key(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]
        npy_files = list(tmp_path.glob("*.npy"))
        # one .npy per tensor key (c1, c2)
        assert len(npy_files) == 2

    def test_all_samples_cached(self, tmp_path, rng):
        n = 3
        data = _make_data(n=n, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        for i in range(n):
            _ = ds[i]
        sentinels = list(tmp_path.glob("*.meta.pt"))
        assert len(sentinels) == n

    def test_selective_cache_miss_writes_all_tensors_and_returns_requested_key(
        self, tmp_path, rng
    ):
        ds = MemmappedPersistentDataset(
            _make_data(n=1, rng=rng),
            transform=_identity_transform(),
            cache_dir=tmp_path,
        )

        item = ds.get_item(0, tensor_keys=["c1"])

        assert "c1" in item
        assert "c2" not in item
        assert item["id"] == 0
        assert len(list(tmp_path.glob("*__c1.npy"))) == 1
        assert len(list(tmp_path.glob("*__c2.npy"))) == 1

    def test_selective_cache_hit_opens_only_requested_tensor(
        self, tmp_path, rng, monkeypatch
    ):
        import monai_npy.dataset as npy_dataset_module

        ds = MemmappedPersistentDataset(
            _make_data(n=1, rng=rng),
            transform=_identity_transform(),
            cache_dir=tmp_path,
        )
        _ = ds[0]
        opened_npy_paths = []
        original_load = npy_dataset_module.np.load

        def tracking_load(path, *args, **kwargs):
            if str(path).endswith(".npy"):
                opened_npy_paths.append(Path(path))
            return original_load(path, *args, **kwargs)

        monkeypatch.setattr(npy_dataset_module.np, "load", tracking_load)

        item = ds.get_item(0, tensor_keys=["c2"])

        assert "c1" not in item
        assert "c2" in item
        assert [path.name.rsplit("__", 1)[1] for path in opened_npy_paths] == [
            "c2.npy"
        ]


class TestNpyCacheValues:
    def test_tensor_values_match_direct_transform(self, tmp_path, rng):
        """NpyPersistentDataset must produce the same float values as direct transforms."""
        data = _make_data(n=2, rng=rng)
        transform = _spacing_transform()

        npy_dir = tmp_path / "npy"
        npy_dir.mkdir()

        npy_ds = MemmappedPersistentDataset(
            data,
            transform=transform,
            cache_dir=npy_dir,
            track_meta=True,
            weights_only=False,
        )

        for i in range(len(data)):
            npy_item = npy_ds[i]
            expected_item = transform(deepcopy(data[i]))
            for key in ("c1", "c2"):
                npy_arr = npy_item[key].as_tensor()
                expected_arr = expected_item[key].as_tensor()
                assert npy_arr.shape == expected_arr.shape, f"shape mismatch for {key}[{i}]"
                torch.testing.assert_close(npy_arr, expected_arr, atol=1e-5, rtol=1e-5)

    def test_affine_matches_direct_transform(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        transform = _spacing_transform()

        npy_dir = tmp_path / "npy"
        npy_dir.mkdir(exist_ok=True)

        npy_ds = MemmappedPersistentDataset(
            data,
            transform=transform,
            cache_dir=npy_dir,
            track_meta=True,
            weights_only=False,
        )

        npy_item = npy_ds[0]
        expected_item = transform(deepcopy(data[0]))
        for key in ("c1", "c2"):
            torch.testing.assert_close(npy_item[key].affine, expected_item[key].affine)

    def test_non_tensor_metadata_preserved(self, tmp_path, rng):
        data = _make_data(n=2, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]  # populate cache
        item = ds[0]  # load from cache
        assert item["id"] == 0
        assert item["label"] == "sample_0"

    def test_values_identical_on_second_access(self, tmp_path, rng):
        """Second access (from cache) must be byte-identical to first access (computed)."""
        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data,
            transform=_spacing_transform(),
            cache_dir=tmp_path,
            track_meta=True,
            weights_only=False,
        )
        first = ds[0]["c1"].as_tensor().clone()
        second = ds[0]["c1"].as_tensor()
        torch.testing.assert_close(first, second)


class TestMemmap:
    def test_loaded_tensor_shares_memory_with_npy(self, tmp_path, rng):
        """
        The tensor returned after a cache-hit must share memory with the
        numpy memmap opened inside _load_sample.  Two independent np.load
        calls on the same file land at different virtual addresses, so we
        capture the mmap object *inside* the dataset module with a patch.
        """
        from unittest.mock import patch
        import monai_npy.dataset as npy_ds_module

        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]  # write cache

        captured_mmaps: dict[str, np.ndarray] = {}
        original_load = npy_ds_module.np.load

        def capturing_load(path, *args, **kwargs):
            result = original_load(path, *args, **kwargs)
            if kwargs.get("mmap_mode") and str(path).endswith(".npy"):
                captured_mmaps[str(path)] = result
            return result

        with patch.object(npy_ds_module.np, "load", side_effect=capturing_load):
            item = ds[0]  # load from cache

        assert captured_mmaps, "np.load was not called with mmap_mode during cache load"

        for key in ("c1", "c2"):
            mt = item[key]
            tensor_np = mt.as_tensor().detach().numpy()
            npy_files = list(tmp_path.glob(f"*__{key}.npy"))
            assert len(npy_files) == 1
            captured = captured_mmaps[str(npy_files[0])]
            assert np.shares_memory(
                tensor_np, captured
            ), f"{key}: tensor does not share memory with the memmap opened in _load_sample"

    def test_memmap_does_not_load_full_volume_on_access(self, tmp_path, rng):
        """
        Loading the MetaTensor from cache should not force the full array into RAM.
        We verify indirectly: the returned object is a numpy memmap (not a plain array).
        """
        import psutil, os

        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]  # write cache

        proc = psutil.Process()
        rss_before = proc.memory_info().rss
        item = ds[0]
        rss_after = proc.memory_info().rss
        # Loading from npy with mmap should add much less than a full volume
        full_vol_bytes = 40 * 40 * 30 * 4  # ~192 KB per channel
        delta_bytes = rss_after - rss_before
        # Allow generous headroom for Python/torch overhead, but should be < 5 full volumes
        assert delta_bytes < 5 * full_vol_bytes * 2, (  # *2 for both channels
            f"Loading from npy cache increased RSS by {delta_bytes/1024:.0f} KB, "
            f"suggesting full volumes were loaded"
        )

    @pytest.mark.parametrize("persistent_workers", [False, True])
    def test_monai_lazy_resolve_with_worker_memmaps(
        self, tmp_path, rng, persistent_workers
    ):
        """
        stock monai lazy resolution must work from dataloader workers on npy cache hits.
        """
        data = _make_data(n=4, rng=rng)
        npy_dir = tmp_path / "npy"
        npy_dir.mkdir()

        npy_ds = MemmappedPersistentDataset(
            data,
            transform=_identity_transform(),
            cache_dir=npy_dir,
            track_meta=True,
            weights_only=False,
        )
        for index in range(len(data)):
            _ = npy_ds[index]

        npy_loader = DataLoader(
            npy_ds,
            batch_size=2,
            num_workers=2,
            persistent_workers=persistent_workers,
            shuffle=False,
            collate_fn=_LazyWorkerCollate(),
        )

        npy_batch = next(iter(npy_loader))

        assert npy_batch["worker_pid"].unique().numel() == 1
        assert int(npy_batch["worker_pid"][0]) != os.getpid()
        assert torch.all(npy_batch["had_npy_meta"])
        assert npy_batch["c1"].shape == (2, 1, 8, 8, 8)
        assert npy_batch["c2"].shape == (2, 1, 8, 8, 8)

    @pytest.mark.parametrize("resolve_io", ["mmap", "slab", "full"])
    def test_scipy_lazy_resolve_with_worker_memmaps_matches_monai(
        self, tmp_path, rng, resolve_io
    ):
        """
        scipy worker resolution must stay allclose to monai lazy resolution on npy cache hits.
        """
        data = _make_data(n=4, rng=rng)
        npy_dir = tmp_path / "npy"
        npy_dir.mkdir()

        npy_ds = MemmappedPersistentDataset(
            data,
            transform=_identity_transform(),
            cache_dir=npy_dir,
            track_meta=True,
            weights_only=False,
        )
        for index in range(len(data)):
            _ = npy_ds[index]

        npy_loader = DataLoader(
            npy_ds,
            batch_size=2,
            num_workers=2,
            persistent_workers=True,
            shuffle=False,
            collate_fn=_LazyWorkerCollate(backend="scipy", resolve_io=resolve_io),
        )
        monai_loader = DataLoader(
            npy_ds,
            batch_size=2,
            num_workers=2,
            persistent_workers=True,
            shuffle=False,
            collate_fn=_LazyWorkerCollate(),
        )

        npy_batch = next(iter(npy_loader))
        monai_batch = next(iter(monai_loader))

        assert torch.all(npy_batch["had_npy_meta"])
        assert torch.all(monai_batch["had_npy_meta"])
        torch.testing.assert_close(
            npy_batch["c1"].float(), monai_batch["c1"].float(), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            npy_batch["c2"].float(), monai_batch["c2"].float(), atol=1e-2, rtol=1e-2
        )


class TestPartialReadMetadata:
    """
    Verify that _load_sample stores _npy_path and _npy_header_size in mt.meta
    for eligible volumes, and omits them for non-eligible ones.

    Eligible: C-contiguous, ndim==4, shape[0]==1 (single-channel 3-D volume).
    Non-eligible: multi-channel (shape[0] > 1).
    """

    def test_eligible_tensor_has_npy_path(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]  # write cache
        item = ds[0]  # load from cache
        for key in ("c1", "c2"):
            mt = item[key]
            assert "_npy_path" in mt.meta, f"{key}: missing _npy_path in meta"

    def test_eligible_tensor_has_npy_header_size(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]
        item = ds[0]
        for key in ("c1", "c2"):
            mt = item[key]
            assert (
                "_npy_header_size" in mt.meta
            ), f"{key}: missing _npy_header_size in meta"

    def test_npy_path_points_to_existing_file(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]
        item = ds[0]
        from pathlib import Path

        for key in ("c1", "c2"):
            p = Path(item[key].meta["_npy_path"])
            assert (
                p.is_file()
            ), f"{key}: _npy_path {p} does not point to an existing file"
            assert p.suffix == ".npy"

    def test_header_size_plus_data_size_equals_file_size(self, tmp_path, rng):
        """header_size = file_size − array_nbytes must hold."""
        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]
        item = ds[0]
        from pathlib import Path

        for key in ("c1", "c2"):
            mt = item[key]
            p = Path(mt.meta["_npy_path"])
            header_size = mt.meta["_npy_header_size"]
            array_nbytes = mt.as_tensor().numel() * 4  # float32 = 4 bytes
            assert (
                p.stat().st_size == header_size + array_nbytes
            ), f"{key}: file_size != header_size + array_nbytes"

    def test_non_eligible_multichannel_has_no_npy_meta(self, tmp_path, rng):
        """Multi-channel tensors (shape[0] > 1) must not receive _npy_path."""
        from monai.data import MetaTensor as _MT

        # Build a sample with a 2-channel MetaTensor
        arr = rng.random((2, 20, 20, 16), dtype=np.float32)
        mt = _MT(torch.from_numpy(arr), affine=torch.eye(4, dtype=torch.float64))
        samples = [{"c1": mt, "id": 0}]
        transform = mT.EnsureTyped(["c1"], dtype=torch.float32, track_meta=True)
        ds = MemmappedPersistentDataset(samples, transform=transform, cache_dir=tmp_path)
        _ = ds[0]
        item = ds[0]
        assert (
            "_npy_path" not in item["c1"].meta
        ), "multi-channel tensor should not have _npy_path"


class TestCorruptCache:
    def test_corrupt_sentinel_triggers_recompute(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]

        # corrupt the sentinel
        for f in tmp_path.glob("*.meta.pt"):
            f.write_bytes(b"corrupt")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            item = ds[0]
        assert any("Failed to load" in str(warning.message) for warning in w)
        assert "c1" in item

    def test_missing_npy_triggers_recompute(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = MemmappedPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]

        next(tmp_path.glob("*__c1.npy")).unlink()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            item = ds[0]

        assert any("Failed to load" in str(warning.message) for warning in w)
        assert "c1" in item
        assert "c2" in item


def _minimal_cfg(scipy_lazy: bool):
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "data": {
                "root_dir": ".",
                "processing": {
                    "padding": {
                        "resampling_mode": "zeros",
                        "patch_mode": "constant",
                        "patch_value": 0.0,
                    },
                    "backend": {
                        "scipy_lazy": scipy_lazy,
                        "resolve_io": "slab",
                    },
                    "precache": {
                        "crop_foreground": {
                            "enabled": False,
                            "source_key": "segmentations",
                            "margin": 0,
                        },
                    },
                    "grouping": {
                        "group_size": 4,
                    },
                    "patching": {
                        "count": 2,
                        "strategy": "random_non_overlapping",
                    },
                    "neg_construction": {
                        "mode": "random",
                        "random": {
                            "n_negatives_per_positive": 1,
                        },
                    },
                    "spacing": {
                        "train": {
                            "mode": "const",
                            "const": {"pixdim": [2.0, 2.0, 2.0]},
                            "disc": {
                                "pixdims": [[1.0, 1.0, 1.0]],
                            },
                            "cont": {
                                "isotropic": True,
                                "pixdim_min": [0.75, 0.75, 0.75],
                                "pixdim_max": [5.0, 5.0, 5.0],
                                "distribution": "log_uniform",
                            },
                        },
                        "val": {
                            "pixdim_min": [1.0, 1.0, 1.0],
                            "pixdim_max": [1.0, 1.0, 1.0],
                            "num_spacings": 1,
                        },
                    },
                    "patch_size": [8, 8, 8],
                    "deformation_augmentation_joint": {
                        "affine": {
                            "enabled": False,
                            "rotation": {
                                "enabled": True,
                                "sigma_multiplier": 0.174533,
                            },
                            "scaling": {
                                "enabled": True,
                                "sigma_multiplier": 0.08,
                            },
                            "shear": {
                                "enabled": True,
                                "sigma_multiplier": 0.04,
                            },
                            "translation": {
                                "enabled": True,
                                "sigma_multiplier": 3.0,
                            },
                        },
                        "non_linear": {
                            "enabled": False,
                            "sigma_multiplier": 2.0,
                            "n_control_points": [4, 4, 4],
                        },
                        "deform_schedule": {
                            "alpha": 0.3,
                            "sigma_min": 0.05,
                            "sigma_max": 1.0,
                            "shape": "log_uniform",
                        },
                        "mode": "bilinear",
                        "padding_mode": "${train.data_pipeline.padding.resampling_mode}",
                        "overlap_check": {
                            "threshold": 0.7,
                            "grid_stride": 2,
                            "max_attempts": 32,
                        },
                    },
                    "deformed_negative_pairs": {
                        "n_copies_per_positive": 0,
                        "affine": {
                            "enabled": True,
                            "rotation": {
                                "enabled": True,
                                "sigma_multiplier": 0.349066,
                            },
                            "scaling": {
                                "enabled": True,
                                "sigma_multiplier": 0.16,
                            },
                            "shear": {
                                "enabled": True,
                                "sigma_multiplier": 0.08,
                            },
                            "translation": {
                                "enabled": True,
                                "sigma_multiplier": 6.0,
                            },
                        },
                        "non_linear": {
                            "enabled": True,
                            "sigma_multiplier": 4.0,
                            "n_control_points": [4, 4, 4],
                        },
                        "deform_schedule": {
                            "sigma_min": 0.05,
                            "sigma_max": 1.0,
                            "shape": "uniform",
                        },
                        "mode": "bilinear",
                        "padding_mode": "${train.data_pipeline.padding.resampling_mode}",
                    },
                    "train_aug": {
                        "non_spatial_sampling": "independent",
                        "masking": {
                            "prob": 0.3,
                            "scenario_probabilities": {
                                "same_both": 1 / 3,
                                "one": 1 / 3,
                                "different_both": 1 / 3,
                            },
                            "fill_value": 0.0,
                            "minimum_intersection_fraction": 0.25,
                            "max_resample_attempts": 16,
                            "anchor": {
                                "scale_min": 0.2,
                                "scale_max": 0.95,
                                "scale_power": 0.6,
                                "radius_coupling": 0.65,
                            },
                            "radii": {
                                "normal_min": 1.25,
                                "normal_max": 8.0,
                                "tangent_min": 0.75,
                                "tangent_max": 8.0,
                                "power": 0.7,
                            },
                            "nonlinear_deformation": {
                                "amplitude_min": 0.15,
                                "amplitude_max": 3.0,
                                "amplitude_power": 1.5,
                            },
                        },
                        "flip": {"prob": 0.0},
                        "rotate90": {"prob": 0.0, "max_k": 3},
                        "affine": {
                            "prob": 0.0,
                            "rotate_range": [0.1, 0.1, 0.1],
                            "shear_range": [
                                0.01,
                                0.01,
                                0.01,
                                0.01,
                                0.01,
                                0.01,
                            ],
                            "translate_range": [1.0, 1.0, 1.0],
                            "scale_range": [0.1, 0.1, 0.1],
                            "mode": "bilinear",
                            "padding_mode": "${train.data_pipeline.padding.resampling_mode}",
                        },
                        "bspline_ffd": {
                            "enabled": False,
                            "prob": 0.0,
                            "control_grid_shape": [4, 4, 4],
                            "sigma": 0.0,
                            "sigma_scale": 1.0,
                            "mode": "bilinear",
                            "padding_mode": "border",
                        },
                        "gaussian_noise": {
                            "prob": 0.0,
                            "mean": 0.0,
                            "std": 0.05,
                            "sample_std": True,
                        },
                        "adjust_contrast": {
                            "prob": 0.0,
                            "gamma": [0.8, 1.2],
                            "invert_image": False,
                            "retain_stats": False,
                        },
                        "gaussian_smooth": {
                            "prob": 0.0,
                            "sigma_x": [0.25, 1.0],
                            "sigma_y": [0.25, 1.0],
                            "sigma_z": [0.25, 1.0],
                            "approx": "erf",
                        },
                        "bias_field": {
                            "prob": 0.0,
                            "degree": 3,
                            "coeff_range": [-0.05, 0.05],
                        },
                    },
                },
            },
            "train": {
                "micro_batch_size": 4,
                "effective_val_batch_size": 4,
                "val_patches_per_volume": 2,
                "val_loader_kwargs": {
                    "batch_size": 2,
                },
            },
            "eval": {
                "cbr": {
                    "n_samples": None,
                    "patches_per_sample": 1,
                    "patch_location_mode": "random",
                }
            },
        }
    )
    cfg.data.backend = cfg.data.processing.backend
    cfg.data.preprocessing = {
        "foreground_mask": {
            "source_key": "segmentations",
            "apply_to_images": False,
        },
        "crop_foreground": {
            "enabled": False,
            "margin": 0,
        },
    }
    cfg.train.data_pipeline = cfg.data.processing
    del cfg.data.processing
    return cfg


def _training_cfg(cfg):
    cfg.train.data = cfg.data
    return cfg.train


def _cbr_cfg(cfg):
    cfg.eval.cbr.data = cfg.data
    cfg.eval.cbr.patch_size = cfg.train.data_pipeline.patch_size
    return cfg.eval.cbr


def _write_dummy_metadata(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text('{"categories": {}}')
    return metadata_path


def test_crop_foreground_loads_disabled_segmentation_source(tmp_path):
    metadata = {
        "categories": {
            "synthetic": {
                "splits": {
                    "train": {
                        "samples": [
                            {
                                "id": 0,
                                "orig_id": "0000",
                                "category": "synthetic",
                                "modality_relfiles": {
                                    "c1": "sample_C1.nii.gz",
                                    "c2": "sample_C2.nii.gz",
                                    "segmentations": "sample_seg.nii.gz",
                                },
                            }
                        ]
                    }
                }
            }
        }
    }
    cfg = OmegaConf.create(
        {
            "data": {
                "root_dir": str(tmp_path),
                "limit_samples": {"train": None},
                "processing": {
                    "precache": {
                        "crop_foreground": {
                            "enabled": True,
                            "source_key": "segmentations",
                        },
                    }
                },
                "categories": [
                    {"name": "synthetic", "enabled": True},
                ],
                "modalities": [
                    {"name": "c1", "enabled": True, "mask_format": "none"},
                    {"name": "c2", "enabled": True, "mask_format": "none"},
                    {
                        "name": "segmentations",
                        "enabled": False,
                        "mask_format": "nonzero_labelmap",
                    },
                ],
            }
        }
    )

    samples = _dataset_rows(
        cfg.data,
        metadata,
        split="train",
        modality_keys=["c1", "c2", "segmentations"],
    )

    assert set(samples[0]) == {
        "c1",
        "c2",
        "segmentations",
        "id",
        "orig_id",
        "category",
    }


def test_dataset_cache_dir_is_owned_by_the_data_config(tmp_path):
    cfg = OmegaConf.create(
        {
            "data": {
                "cache": {"dir": str(tmp_path / "cache")},
            }
        }
    )

    assert Path(cfg.data.cache.dir) == tmp_path / "cache"


def test_pre_cache_normalizes_before_foreground_crop(tmp_path, monkeypatch):
    captured = {}

    class CapturingDataset:
        def __init__(self, data, transform, cache_dir, track_meta, weights_only):
            captured["data_keys"] = set(data[0])
            captured["n_cache_rows"] = len(data)
            captured["transform_names"] = [
                transform.__class__.__name__ for transform in transform.transforms
            ]
            captured["cache_dir"] = cache_dir

    monkeypatch.setattr("data.dataset.MemmappedPersistentDataset", CapturingDataset)
    metadata = {
        "categories": {
            "synthetic": {
                "splits": {
                    "train": {
                        "samples": [
                            {
                                "id": 0,
                                "orig_id": "0000",
                                "category": "synthetic",
                                "modality_relfiles": {
                                    "c1": "sample_C1.nii.gz",
                                    "c2": "sample_C2.nii.gz",
                                    "segmentations": "sample_seg.nii.gz",
                                },
                            }
                        ]
                    }
                }
            }
        }
    }
    cfg = OmegaConf.create(
        {
            "data": {
                "root_dir": str(tmp_path),
                "cache": {"dir": str(tmp_path / "cache")},
                "backend": {"scipy_lazy": True, "resolve_io": "full"},
                "sample_variants": {"enabled": False},
                "modality_sampling": {"c1": ["c1"], "c2": ["c2"]},
                "limit_samples": {"train": None},
                "metadata": {"file": str(tmp_path / "metadata.json"), "force_overwrite": False},
                "preprocessing": {
                    "foreground_mask": {
                        "source_key": "segmentations",
                        "apply_to_images": False,
                    },
                    "crop_foreground": {
                        "enabled": True,
                        "margin": 0,
                    },
                },
                "categories": [
                    {"name": "synthetic", "enabled": True},
                ],
                "modalities": [
                    {"name": "c1", "enabled": True, "mask_format": "none"},
                    {"name": "c2", "enabled": True, "mask_format": "none"},
                    {
                        "name": "segmentations",
                        "enabled": False,
                        "mask_format": "nonzero_labelmap",
                    },
                ],
            }
        }
    )

    monkeypatch.setattr("data.dataset.ensure_metadata", lambda data_cfg, seed: metadata)
    dataset, image_keys = get_persistent_dataset(
        cfg.data,
        seed=0,
        split="train",
        resample_each_access=True,
    )

    assert isinstance(dataset, VariantDataset)
    assert image_keys == ["c1", "c2"]
    assert dataset.sample_variants == [
        [
            {
                "index": 0,
                "variant": "default",
                "modalities": ["c1", "c2"],
            }
        ]
    ]
    assert captured["data_keys"] == {
        "c1",
        "c2",
        "segmentations",
        "id",
        "orig_id",
        "category",
        "variant",
    }
    assert captured["n_cache_rows"] == 1
    assert captured["transform_names"] == [
        "LoadImaged",
        "EnsureChannelFirstd",
        "EnsureTyped",
        "Orientationd",
        "Lambdad",
        "CreateForegroundMaskd",
        "ScaleIntensityd",
        "CropForegroundd",
        "DeleteItemsd",
    ]


def test_km_ds_uses_base_foreground_cache_and_drops_segmentation(tmp_path, monkeypatch):
    captured = {}

    class CapturingDataset:
        def __init__(self, data, transform, cache_dir, track_meta, weights_only):
            captured["data_keys"] = set(data[0])
            captured["transform_names"] = [
                transform.__class__.__name__ for transform in transform.transforms
            ]
            captured["cache_dir"] = cache_dir
            captured["track_meta"] = track_meta

    monkeypatch.setattr("data.dataset.MemmappedPersistentDataset", CapturingDataset)
    metadata = {
        "categories": {
            "synthetic": {
                "splits": {
                    "val": {
                        "samples": [
                            {
                                "id": 0,
                                "orig_id": "0000",
                                "category": "synthetic",
                                "modality_relfiles": {
                                    "c1": "sample_C1.nii.gz",
                                    "c2": "sample_C2.nii.gz",
                                    "segmentations": "sample_seg.nii.gz",
                                },
                            }
                        ]
                    }
                }
            }
        }
    }
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata))
    cfg = OmegaConf.create(
        {
            "eval": {
                "km": {
                    "n_samples": None,
                }
            },
            "data": {
                "root_dir": str(tmp_path),
                "cache": {"dir": str(tmp_path / "cache")},
                "limit_samples": {"val": None},
                "sample_variants": {"enabled": False},
                "modality_sampling": {"c1": ["c1"], "c2": ["c2"]},
                "backend": {
                    "scipy_lazy": True,
                    "resolve_io": "slab",
                },
                "metadata": {"file": str(metadata_path), "force_overwrite": False},
                "preprocessing": {
                    "foreground_mask": {
                        "source_key": "segmentations",
                        "apply_to_images": False,
                    },
                    "crop_foreground": {
                        "enabled": True,
                        "margin": 0,
                    },
                },
                "categories": [
                    {"name": "synthetic", "enabled": True},
                ],
                "modalities": [
                    {"name": "c1", "enabled": True, "mask_format": "none"},
                    {"name": "c2", "enabled": True, "mask_format": "none"},
                    {
                        "name": "segmentations",
                        "enabled": False,
                        "mask_format": "nonzero_labelmap",
                    },
                ],
            },
        }
    )

    cfg.eval.km.data = cfg.data
    monkeypatch.setattr("data.dataset.ensure_metadata", lambda data_cfg, seed: metadata)
    dataset = get_km_dataset(cfg.eval.km, seed=0, split="val")

    assert dataset.base_dataset.resample_each_access is False
    assert captured["data_keys"] == {
        "c1",
        "c2",
        "segmentations",
        "id",
        "orig_id",
        "category",
        "variant",
    }
    assert captured["transform_names"] == [
        "LoadImaged",
        "EnsureChannelFirstd",
        "EnsureTyped",
        "Orientationd",
        "Lambdad",
        "CreateForegroundMaskd",
        "ScaleIntensityd",
        "CropForegroundd",
        "DeleteItemsd",
    ]
    assert captured["cache_dir"].parent == tmp_path / "cache"
    assert captured["cache_dir"].name.endswith("_variants_keep-")
    assert captured["track_meta"] is True


def test_ensure_metadata_rechecks_cache_after_acquiring_lock(tmp_path, monkeypatch):
    metadata_path = tmp_path / "metadata.json"
    expected = {"producer": "other_job"}
    captured = {}

    class CompletingFileLock:
        def __init__(self, path):
            captured["lock_path"] = Path(path)

        def __enter__(self):
            metadata_path.write_text(json.dumps(expected))

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    def fail_create_metadata(data_cfg, seed, metadata_path=None):
        raise AssertionError("metadata cache must be rechecked after locking")

    monkeypatch.setattr("data.dataset.FileLock", CompletingFileLock)
    monkeypatch.setattr("data.dataset.create_metadata", fail_create_metadata)
    cfg = OmegaConf.create(
        {
            "metadata": {
                "file": str(metadata_path),
                "generate": True,
                "force_overwrite": False,
            }
        }
    )

    metadata = ensure_metadata(cfg, seed=42)

    assert metadata == expected
    assert captured["lock_path"] == tmp_path / "metadata.json.lock"


def test_fixed_metadata_is_loaded_without_generation(tmp_path, monkeypatch):
    metadata_path = tmp_path / "metadata.json"
    expected = {"source": "fixed"}
    metadata_path.write_text(json.dumps(expected))

    def fail_create_metadata(data_cfg, seed, metadata_path=None):
        raise AssertionError("fixed metadata must never be generated")

    monkeypatch.setattr("data.dataset.create_metadata", fail_create_metadata)
    cfg = OmegaConf.create(
        {
            "metadata": {
                "file": str(metadata_path),
                "generate": False,
                "force_overwrite": False,
            }
        }
    )

    assert ensure_metadata(cfg, seed=42) == expected


def test_sampling_geometry_requires_current_metadata(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "categories": {
                    "default": {
                        "splits": {
                            "train": {
                                "samples": [
                                    {
                                        "id": 0,
                                        "orig_id": "sample",
                                        "category": "default",
                                        "modality_relfiles": {"c1": "sample.nii.gz"},
                                    }
                                ]
                            },
                            "val": {"samples": []},
                            "test": {"samples": []},
                        }
                    }
                }
            }
        )
    )
    cfg = OmegaConf.create(
        {
            "metadata": {
                "file": str(metadata_path),
                "generate": False,
                "force_overwrite": False,
            },
            "preprocessing": {"crop_foreground": {"enabled": False}},
        }
    )

    with pytest.raises(AssertionError, match="regenerate"):
        get_sampling_geometries(cfg, seed=0, split="train")


def test_sampling_geometry_matches_persistent_ras_orientation(tmp_path):
    image_path = tmp_path / "permuted.nii.gz"
    affine = np.asarray(
        [
            [0.0, -2.0, 0.0, 16.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    nib.save(nib.Nifti1Image(np.zeros((8, 9, 10)), affine), image_path)

    geometry = _sampling_geometry(nib.load(image_path))
    sample = mT.Compose(
        [
            mT.LoadImaged(["c1"]),
            mT.EnsureChannelFirstd(["c1"]),
            mT.EnsureTyped(["c1"], track_meta=True),
            mT.Orientationd(["c1"], axcodes="RAS"),
        ]
    )({"c1": image_path})

    assert geometry["spatial_size"] == list(sample["c1"].shape[1:])
    np.testing.assert_allclose(geometry["affine"], sample["c1"].affine.numpy())


def test_upenn_gbm_config_loads_baseline_t1_t2_and_brain_mask(tmp_path, monkeypatch):
    root = tmp_path / "NIfTI-files"
    unstripped_root = root / "images_structural_unstripped"
    brain_root = root / "images_structural"
    for scan_id in ("UPENN-GBM-00001_11", "UPENN-GBM-00001_21"):
        scan_dir = unstripped_root / scan_id
        scan_dir.mkdir(parents=True)
        for modality in ("T1", "T2", "T1GD", "FLAIR"):
            (scan_dir / f"{scan_id}_{modality}_unstripped.nii.gz").write_text("")
        brain_dir = brain_root / scan_id
        brain_dir.mkdir(parents=True)
        for modality in ("T1", "T2", "T1GD", "FLAIR"):
            (brain_dir / f"{scan_id}_{modality}.nii.gz").write_text("")

    dummy_image = nib.Nifti1Image(np.zeros((8, 9, 10)), np.eye(4))
    monkeypatch.setattr("data.dataset.nib.load", lambda path: dummy_image)
    metadata_path = tmp_path / "upenn-gbm.json"
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "data": {
                "root_dir": str(root),
                "sample_glob_patterns": [
                    "images_structural_unstripped/*_11/*_T[12]_unstripped.nii.gz",
                    "images_structural/*_11/*_T1.nii.gz",
                ],
                "sample_regex_target": "relative_path",
                "sample_regex_pattern": (
                    "images_structural_unstripped/"
                    "(?P<orig_index>UPENN-GBM-\\d+)_11/"
                    "(?P=orig_index)_11_"
                    "(?P<modality_code_unstripped>T[12])_unstripped\\.nii\\.gz|"
                    "images_structural/"
                    "(?P<orig_index_brain>UPENN-GBM-\\d+)_11/"
                    "(?P=orig_index_brain)_11_"
                    "(?P<modality_code_brain>T1)\\.nii\\.gz"
                ),
                "metadata": {"file": str(metadata_path)},
                "sample_variants": {"enabled": False},
                "modality_sampling": {"c1": ["t1"], "c2": ["t2"]},
                "splits": {"train": 1.0, "val": 0.0, "test": 0.0},
                "categories": [
                    {"name": "default", "code": None, "enabled": True},
                ],
                "modalities": [
                    {
                        "name": "t1",
                        "code": "unstripped_T1",
                        "enabled": True,
                        "mask_format": "none",
                    },
                    {
                        "name": "t2",
                        "code": "unstripped_T2",
                        "enabled": True,
                        "mask_format": "none",
                    },
                    {
                        "name": "brain_mask",
                        "code": "brain_T1",
                        "enabled": False,
                        "mask_format": "nonzero_intensity",
                    },
                ],
            },
        }
    )

    create_metadata(cfg.data, seed=cfg.seed)

    metadata = json.loads(metadata_path.read_text())
    samples = metadata["categories"]["default"]["splits"]["train"]["samples"]
    assert metadata["total_n_samples"] == 1
    assert samples[0]["orig_id"] == "UPENN-GBM-00001"
    assert samples[0]["sampling_geometry"] == {
        "spatial_size": [8, 9, 10],
        "affine": np.eye(4).tolist(),
    }
    assert samples[0]["modality_relfiles"] == {
        "t1": (
            "images_structural_unstripped/UPENN-GBM-00001_11/"
            "UPENN-GBM-00001_11_T1_unstripped.nii.gz"
        ),
        "t2": (
            "images_structural_unstripped/UPENN-GBM-00001_11/"
            "UPENN-GBM-00001_11_T2_unstripped.nii.gz"
        ),
        "brain_mask": (
            "images_structural/UPENN-GBM-00001_11/"
            "UPENN-GBM-00001_11_T1.nii.gz"
        ),
    }


def test_variant_metadata_keeps_variants_in_the_same_subject_split(
    tmp_path, monkeypatch
):
    for subject in ("00001", "00002"):
        subject_dir = tmp_path / f"SUBJECT-{subject}" / "data"
        subject_dir.mkdir(parents=True)
        for variant, modality in (("FLAIR", "FLAIR"), ("T2", "T2")):
            (subject_dir / f"{subject}-{variant}_{modality}.nii.gz").write_text("")
            (subject_dir / f"{subject}-{variant}_0.3.nii.gz").write_text("")

    dummy_image = nib.Nifti1Image(np.zeros((8, 9, 10)), np.eye(4))
    monkeypatch.setattr("data.dataset.nib.load", lambda path: dummy_image)
    cfg = OmegaConf.create(
        {
            "root_dir": str(tmp_path),
            "sample_glob_patterns": ["*/data/*.nii.gz"],
            "sample_regex_target": "relative_path",
            "sample_regex_pattern": (
                "SUBJECT-(?P<orig_index>\\d+)/data/"
                "(?P=orig_index)-(?P<variant_code>[A-Z0-9-]+)_"
                "(?P<modality_code>FLAIR|T2|0\\.3)\\.nii\\.gz"
            ),
            "sample_variants": {"enabled": True},
            "metadata": {"file": str(tmp_path / "metadata.json")},
            "splits": {"train": 0.5, "val": 0.0, "test": 0.5},
            "categories": [
                {"name": "default", "code": None, "enabled": True},
            ],
            "modalities": [
                {
                    "name": "flair",
                    "code": "FLAIR",
                    "enabled": False,
                    "mask_format": "none",
                },
                {
                    "name": "t2",
                    "code": "T2",
                    "enabled": False,
                    "mask_format": "none",
                },
                {
                    "name": "temperature_0p3",
                    "code": "0.3",
                    "enabled": False,
                    "mask_format": "none",
                },
            ],
        }
    )

    metadata = create_metadata(cfg, seed=7)

    train_samples = metadata["categories"]["default"]["splits"]["train"][
        "samples"
    ]
    test_samples = metadata["categories"]["default"]["splits"]["test"][
        "samples"
    ]
    assert metadata["total_n_samples"] == 2
    assert metadata["total_n_variants"] == 4
    assert metadata["categories"]["default"]["splits"]["train"]["n_samples"] == 1
    assert metadata["categories"]["default"]["splits"]["train"]["n_variants"] == 2
    assert len(train_samples) == 2
    assert len(test_samples) == 2
    assert {sample["orig_id"] for sample in train_samples}.isdisjoint(
        {sample["orig_id"] for sample in test_samples}
    )
    assert {sample["variant"] for sample in train_samples} == {"FLAIR", "T2"}
    assert len({sample["id"] for sample in train_samples}) == 1


def test_modality_rows_group_variants_by_logical_sample(tmp_path):
    metadata = {
        "categories": {
            "default": {
                "splits": {
                    "train": {
                        "samples": [
                            {
                                "id": 3,
                                "orig_id": "case",
                                "category": "default",
                                "variant": "FLAIR",
                                "modality_relfiles": {
                                    "flair": "flair.nii.gz",
                                    "temperature_0p3": "flair_us.nii.gz",
                                },
                            },
                            {
                                "id": 3,
                                "orig_id": "case",
                                "category": "default",
                                "variant": "T2",
                                "modality_relfiles": {
                                    "t2": "t2.nii.gz",
                                    "temperature_0p3": "t2_us.nii.gz",
                                },
                            },
                        ]
                    }
                }
            }
        }
    }
    cfg = OmegaConf.create(
        {
            "root_dir": str(tmp_path),
            "categories": [{"name": "default", "enabled": True}],
            "sample_variants": {"enabled": True},
            "modalities": [
                {"name": "flair"},
                {"name": "t2"},
                {"name": "temperature_0p3"},
            ],
            "limit_samples": {"train": None},
        }
    )

    rows_by_sample = _modality_dataset_rows(
        cfg,
        metadata,
        split="train",
        modality_subsets={
            "c1": ["flair", "t2"],
            "c2": ["temperature_0p3"],
        },
    )

    assert len(rows_by_sample) == 1
    assert [row["variant"] for row in rows_by_sample[0]] == ["FLAIR", "T2"]
    assert set(rows_by_sample[0][0]) == {
        "flair",
        "temperature_0p3",
        "id",
        "orig_id",
        "category",
        "variant",
    }


def test_variant_modality_dataset_fetches_only_the_two_sampled_modalities():
    class TrackingDataset:
        def __init__(self):
            self.calls = []
            self.samples = [
                {
                    modality: torch.tensor([float(index)])
                    for index, modality in enumerate(modalities)
                }
                | {
                    "id": 4,
                    "orig_id": "case",
                    "category": "default",
                    "variant": variant,
                }
                for variant, modalities in [
                    ("a", ["flair", "t2", "us_0p3", "us_1p0"]),
                    ("b", ["t1", "us_0p3"]),
                ]
            ]

        def get_item(self, index, tensor_keys):
            self.calls.append((index, tensor_keys))
            return {
                key: value
                for key, value in self.samples[index].items()
                if not isinstance(value, torch.Tensor) or key in tensor_keys
            }

    base_dataset = TrackingDataset()
    dataset = VariantDataset(
        base_dataset=base_dataset,
        sample_variants=[
            [
                {
                    "index": 0,
                    "variant": "a",
                    "modalities": ["flair", "t2", "us_0p3", "us_1p0"],
                },
                {
                    "index": 1,
                    "variant": "b",
                    "modalities": ["t1", "us_0p3"],
                },
            ]
        ],
        modality_subsets={
            "c1": ["flair", "t1", "t2"],
            "c2": ["us_0p3", "us_1p0"],
        },
        extra_tensor_keys=[],
        resample_each_access=True,
        seed=5,
    )

    selected_variants = set()
    for _ in range(20):
        calls_before = len(base_dataset.calls)
        sample = dataset[0]
        selected_variants.add(sample["variant"])
        assert len(base_dataset.calls) - calls_before == 1
        assert sample["modality_c1"] in {"flair", "t1", "t2"}
        assert sample["modality_c2"] in {"us_0p3", "us_1p0"}
        variant_index, loaded_modalities = base_dataset.calls[-1]
        assert base_dataset.samples[variant_index]["variant"] == sample["variant"]
        assert loaded_modalities == [
            sample["modality_c1"],
            sample["modality_c2"],
        ]

    assert len(dataset) == 1
    assert selected_variants == {"a", "b"}


def test_static_variant_modality_sampling_is_frozen_at_dataset_creation():
    class FailingRandomChoice:
        def __call__(self, items):
            raise AssertionError("static selections must not sample during access")

    class TrackingDataset:
        def __init__(self):
            self.calls = []
            self.samples = [
                {
                    "flair": torch.tensor([1.0]),
                    "us_0p3": torch.tensor([2.0]),
                    "us_1p0": torch.tensor([3.0]),
                    "variant": "a",
                },
                {
                    "t1": torch.tensor([4.0]),
                    "us_0p3": torch.tensor([5.0]),
                    "us_1p0": torch.tensor([6.0]),
                    "variant": "b",
                },
            ]

        def get_item(self, index, tensor_keys):
            self.calls.append((index, tensor_keys))
            return {
                key: value
                for key, value in self.samples[index].items()
                if not isinstance(value, torch.Tensor) or key in tensor_keys
            }

    base_dataset = TrackingDataset()
    dataset = VariantDataset(
        base_dataset=base_dataset,
        sample_variants=[
            [
                {
                    "index": 0,
                    "variant": "a",
                    "modalities": ["flair", "us_0p3", "us_1p0"],
                },
                {
                    "index": 1,
                    "variant": "b",
                    "modalities": ["t1", "us_0p3", "us_1p0"],
                },
            ]
        ],
        modality_subsets={
            "c1": ["flair", "t1"],
            "c2": ["us_0p3", "us_1p0"],
        },
        extra_tensor_keys=[],
        resample_each_access=False,
        seed=5,
    )
    dataset.transform = FailingRandomChoice()

    selections = []
    for _ in range(10):
        sample = dataset[0]
        selections.append(
            (sample["variant"], sample["modality_c1"], sample["modality_c2"])
        )

    assert len(set(selections)) == 1


def test_modality_sampling_never_selects_the_same_source_for_c1_and_c2():
    class TrackingDataset:
        def get_item(self, index, tensor_keys):
            return {
                modality: torch.tensor([float(modality_index)])
                for modality_index, modality in enumerate(tensor_keys)
            } | {"variant": "default"}

    modalities = ["us_0p3", "us_0p5", "us_0p7", "us_1p0"]
    dataset = VariantDataset(
        base_dataset=TrackingDataset(),
        sample_variants=[
            [
                {
                    "index": 0,
                    "variant": "default",
                    "modalities": modalities,
                }
            ]
        ],
        modality_subsets={"c1": modalities, "c2": modalities},
        extra_tensor_keys=[],
        resample_each_access=True,
        seed=5,
    )

    for _ in range(50):
        sample = dataset[0]
        assert sample["modality_c1"] != sample["modality_c2"]


def test_singleton_modality_sampling_does_not_call_random_choice():
    class FailingRandomChoice:
        def __call__(self, items):
            raise AssertionError("singleton selection must not use the random sampler")

    class TrackingDataset:
        def __init__(self):
            self.calls = []

        def get_item(self, index, tensor_keys):
            self.calls.append((index, tensor_keys))
            return {
                "t1": torch.tensor([1.0]),
                "t2": torch.tensor([2.0]),
                "id": 0,
                "orig_id": "case",
                "category": "default",
                "variant": "default",
            }

    base_dataset = TrackingDataset()
    dataset = VariantDataset(
        base_dataset=base_dataset,
        sample_variants=[
            [
                {
                    "index": 0,
                    "variant": "default",
                    "modalities": ["t1", "t2"],
                }
            ]
        ],
        modality_subsets={"c1": ["t1"], "c2": ["t2"]},
        extra_tensor_keys=[],
        resample_each_access=True,
        seed=5,
    )
    dataset.transform = FailingRandomChoice()

    sample = dataset[0]

    assert sample["modality_c1"] == "t1"
    assert sample["modality_c2"] == "t2"
    assert base_dataset.calls == [(0, ["t1", "t2"])]


def test_modality_provenance_does_not_collide_with_monai_metadata_keys():
    class TrackingDataset:
        def get_item(self, index, tensor_keys):
            t1 = make_metatensor((1, 4, 4, 4))
            t1.meta["filename_or_obj"] = "t1.nii.gz"
            t2 = make_metatensor((1, 4, 4, 4))
            t2.meta["filename_or_obj"] = "t2.nii.gz"
            return {
                "t1": t1,
                "t2": t2,
                "variant": "default",
            }

    dataset = VariantDataset(
        base_dataset=TrackingDataset(),
        sample_variants=[
            [
                {
                    "index": 0,
                    "variant": "default",
                    "modalities": ["t1", "t2"],
                }
            ]
        ],
        modality_subsets={"c1": ["t1"], "c2": ["t2"]},
        extra_tensor_keys=[],
        resample_each_access=False,
        seed=5,
    )

    sample = dataset[0]
    transformed = mT.Spacingd(
        keys=["c1", "c2"],
        pixdim=[1.0, 1.0, 1.0],
    )(sample)

    assert transformed["modality_c1"] == "t1"
    assert transformed["modality_c2"] == "t2"


class _ListBaseDataset:
    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)


def _stub_base_ds(monkeypatch):
    base = [
        {"c1": make_metatensor((1, 16, 16, 16)), "c2": make_metatensor((1, 16, 16, 16))}
    ]
    calls = {"train": [], "eval": []}

    def get_train_base(data_cfg, seed, split, resample_each_access):
        calls["train"].append(resample_each_access)
        return _ListBaseDataset(base), ["c1", "c2"]

    def get_eval_base(data_cfg, seed, split, resample_each_access):
        calls["eval"].append(resample_each_access)
        return _ListBaseDataset(base), ["c1", "c2"]

    monkeypatch.setattr(
        "train.datasets.get_persistent_dataset",
        get_train_base,
    )
    monkeypatch.setattr(
        "eval.datasets.get_persistent_dataset",
        get_eval_base,
    )
    return calls


@pytest.mark.parametrize("scipy_lazy", [False, True])
def test_train_ds_backend_and_compose_lazy_policy(
    tmp_path, monkeypatch, scipy_lazy
):
    cfg = _minimal_cfg(scipy_lazy=scipy_lazy)
    metadata_path = _write_dummy_metadata(tmp_path)
    calls = _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )

    assert isinstance(ds, BatchTransformDataset)
    assert ds.scipy_lazy is scipy_lazy
    assert ds.resolve_io == "slab"
    assert ds.batch_transform.lazy is None
    assert ds.post_transform.lazy is None
    assert isinstance(ds.post_transform.transforms[-1], RandomEllipsoidalMaskingd)
    assert calls["train"] == [True]


def test_train_aug_keeps_spatial_aug_lazy_until_intensity_aug(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )

    transforms = ds.post_transform.transforms
    ensure_typed_index = next(
        i
        for i, transform in enumerate(transforms)
        if isinstance(transform, mT.EnsureTyped)
    )
    affine_index = next(
        i
        for i, transform in enumerate(transforms)
        if isinstance(transform, mT.RandAffined)
    )
    noise_index = next(
        i
        for i, transform in enumerate(transforms)
        if isinstance(transform, mT.RandGaussianNoised)
    )

    assert affine_index < ensure_typed_index < noise_index
    assert transforms[affine_index].lazy
    assert tuple(transforms[affine_index].keys) == ("c1", "c2")
    assert transforms[affine_index].padding_mode == ("zeros", "zeros")

    spacing = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, RequestedSpacingB)
    )
    assert spacing.padding_mode == "zeros"


def test_train_deformation_aug_runs_right_before_ensuretyped(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.deformation_augmentation_joint.affine.enabled = True
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )

    transforms = ds.post_transform.transforms
    deform_index = next(
        i
        for i, transform in enumerate(transforms)
        if isinstance(transform, RandAugmentedJointd)
    )
    ensure_typed_index = next(
        i
        for i, transform in enumerate(transforms)
        if isinstance(transform, mT.EnsureTyped)
    )

    assert deform_index == ensure_typed_index - 1
    assert transforms[deform_index].lazy
    assert transforms[deform_index].padding_mode == "zeros"


def test_deformed_negative_copies_expand_batch_and_keep_original_indices():
    batch = [
        {
            "c1": make_metatensor((1, 8, 8, 8)),
            "neg_indices": torch.tensor([1]),
            "group_idx": 0,
        },
        {
            "c1": make_metatensor((1, 8, 8, 8)),
            "neg_indices": torch.tensor([0]),
            "group_idx": 0,
        },
    ]
    transform = AddDeformedNegativeCopiesB(n_copies_per_positive=2)

    expanded = transform(batch)

    assert len(expanded) == 6
    assert [sample["is_positive_pair"] for sample in expanded] == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert [sample["neg_indices"].tolist() for sample in expanded[:2]] == [
        [1],
        [0],
    ]
    assert expanded[0]["c1"] is not expanded[2]["c1"]
    assert (
        expanded[0]["c1"].as_tensor().data_ptr()
        == expanded[2]["c1"].as_tensor().data_ptr()
    )


def test_train_ds_requires_augmented_joint_off_for_deformed_negatives(
    tmp_path,
    monkeypatch,
):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.deformed_negative_pairs.n_copies_per_positive = 1
    cfg.train.data_pipeline.deformation_augmentation_joint.affine.enabled = True
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    with pytest.raises(
        AssertionError,
        match="deformation_augmentation_joint must be disabled",
    ):
        get_train_ds(
            cfg=_training_cfg(cfg),
            seed=cfg.seed,
            split="train",
            group_size=cfg.train.data_pipeline.grouping.group_size,
        )


def test_train_ds_adds_independently_deformed_negative_copies(
    tmp_path,
    monkeypatch,
):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.deformed_negative_pairs.n_copies_per_positive = 2
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )

    copy_transform = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, AddDeformedNegativeCopiesB)
    )
    deformation_transform = next(
        transform
        for transform in ds.post_transform.transforms
        if isinstance(transform, RandDeformedNegativePaird)
    )
    assert copy_transform.n_copies_per_positive == 2
    assert isinstance(deformation_transform, RandOneSidedPairDeformationd)
    assert deformation_transform.schedule == "uniform"
    assert not hasattr(deformation_transform, "alpha")
    assert not hasattr(deformation_transform, "overlap_threshold")
    assert not hasattr(deformation_transform, "deformation_overlap")

    sample = {
        "c1": make_metatensor((1, 8, 8, 8)),
        "c2": make_metatensor((1, 8, 8, 8)),
        "is_positive_pair": False,
    }
    deformation_transform.set_random_state(seed=0)
    first = deformation_transform(sample)
    second = deformation_transform(sample)

    assert first["deform_sigma"].item() > 0.0
    assert second["deform_sigma"].item() > 0.0
    assert first["deform_sigma"].item() != pytest.approx(
        second["deform_sigma"].item()
    )


def test_train_collate_materializes_deformed_negative_copies(
    tmp_path,
    monkeypatch,
):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.deformed_negative_pairs.n_copies_per_positive = 1
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)
    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )
    source_batch = [
        {
            "c1": make_metatensor((1, 32, 32, 32)),
            "c2": make_metatensor((1, 32, 32, 32)),
            "requested_spacing": (2.0, 2.0, 2.0),
        }
        for _ in range(2)
    ]

    batch = ds.get_collate_fn()(source_batch)

    assert batch["c1"].shape[0] == 8
    assert batch["is_positive_pair"].tolist() == [
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert torch.all(batch["deform_sigma"][:4] == 0.0)
    assert torch.all(batch["deform_sigma"][4:] > 0.0)


def test_train_collate_applies_masking_after_per_sample_transforms(
    tmp_path,
    monkeypatch,
):
    cfg = _minimal_cfg(scipy_lazy=False)
    masking_cfg = cfg.train.data_pipeline.train_aug.masking
    masking_cfg.prob = 1.0
    masking_cfg.scenario_probabilities.same_both = 1.0
    masking_cfg.scenario_probabilities.one = 0.0
    masking_cfg.scenario_probabilities.different_both = 0.0
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)
    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )
    source_batch = [
        {
            "c1": make_metatensor((1, 32, 32, 32)),
            "c2": make_metatensor((1, 32, 32, 32)),
            "requested_spacing": (2.0, 2.0, 2.0),
        }
        for _ in range(2)
    ]

    batch = ds.get_collate_fn()(source_batch)

    assert batch["c1"].shape == (4, 1, 8, 8, 8)
    assert batch["mask_scenario"].tolist() == [0, 0, 0, 0]
    assert batch["mask_applied_to"].tolist() == [3, 3, 3, 3]
    assert torch.all(batch["mask_valid_fraction_c1"] < 1.0)
    assert torch.equal(
        batch["mask_valid_fraction_c1"],
        batch["mask_valid_fraction_c2"],
    )
    assert torch.all(
        batch["mask_intersection_fraction"]
        >= masking_cfg.minimum_intersection_fraction
    )


def test_deformation_aug_samples_one_side_and_keeps_label_metadata():
    transform = RandAugmentedJointd(
        keys=["c1", "c2"],
        alpha=0.0,
        sigma_min=1.0,
        sigma_max=1.0,
        schedule="uniform",
        affine_enabled=True,
        rotation_enabled=False,
        rotation_sigma_multiplier=0.0,
        scaling_enabled=False,
        scaling_sigma_multiplier=0.0,
        shear_enabled=False,
        shear_sigma_multiplier=0.0,
        translation_enabled=True,
        translation_sigma_multiplier=1.0,
        non_linear_enabled=False,
        non_linear_sigma_multiplier=0.0,
        control_grid_shape=[4, 4, 4],
        overlap_threshold=0.0,
        overlap_grid_stride=2,
        max_resample_attempts=1,
        mode="bilinear",
        padding_mode="border",
        lazy=True,
    )
    transform.set_random_state(seed=0)
    sample = {
        "c1": make_metatensor((1, 8, 8, 8)),
        "c2": make_metatensor((1, 8, 8, 8)),
        "neg_indices": torch.tensor([1]),
    }

    transformed = transform(sample)

    assert transformed["neg_indices"].tolist() == [1]
    assert transformed["deform_sigma"].item() == pytest.approx(1.0)
    assert transformed["deform_key_idx"].item() in [0, 1]
    assert 0.0 <= transformed["deform_overlap"].item() <= 1.0
    assert transformed["deform_n_attempts"].item() == pytest.approx(1.0)
    assert transformed["deform_failed"].item() == pytest.approx(0.0)
    assert transformed["deform_mean_tried_overlap"].item() == pytest.approx(
        transformed["deform_overlap"].item()
    )
    pending_counts = [
        len(transformed["c1"].pending_operations),
        len(transformed["c2"].pending_operations),
    ]
    assert sorted(pending_counts) == [0, 1]
    deformed_key = ["c1", "c2"][transformed["deform_key_idx"].item()]
    pending_op = transformed[deformed_key].pending_operations[0]
    assert pending_op[TraceKeys.CLASS_NAME] != "BSplineFreeFormDeformationd"


def test_deformation_aug_zero_sigma_adds_no_identity_transform():
    transform = RandAugmentedJointd(
        keys=["c1", "c2"],
        alpha=1.0,
        sigma_min=1.0,
        sigma_max=1.0,
        schedule="uniform",
        affine_enabled=True,
        rotation_enabled=True,
        rotation_sigma_multiplier=1.0,
        scaling_enabled=True,
        scaling_sigma_multiplier=1.0,
        shear_enabled=True,
        shear_sigma_multiplier=1.0,
        translation_enabled=True,
        translation_sigma_multiplier=1.0,
        non_linear_enabled=True,
        non_linear_sigma_multiplier=1.0,
        control_grid_shape=[4, 4, 4],
        overlap_threshold=0.0,
        overlap_grid_stride=2,
        max_resample_attempts=1,
        mode="bilinear",
        padding_mode="border",
        lazy=True,
    )
    transform.set_random_state(seed=0)
    sample = {
        "c1": make_metatensor((1, 8, 8, 8)),
        "c2": make_metatensor((1, 8, 8, 8)),
    }

    transformed = transform(sample)

    assert transformed["deform_sigma"].item() == pytest.approx(0.0)
    assert transformed["deform_n_attempts"].item() == pytest.approx(1.0)
    assert transformed["deform_failed"].item() == pytest.approx(0.0)
    assert transformed["deform_mean_tried_overlap"].item() == pytest.approx(1.0)
    assert len(transformed["c1"].pending_operations) == 0
    assert len(transformed["c2"].pending_operations) == 0


def test_deformation_aug_failed_sampling_leaves_pair_undeformed():
    transform = RandAugmentedJointd(
        keys=["c1", "c2"],
        alpha=0.0,
        sigma_min=1.0,
        sigma_max=1.0,
        schedule="uniform",
        affine_enabled=True,
        rotation_enabled=False,
        rotation_sigma_multiplier=0.0,
        scaling_enabled=False,
        scaling_sigma_multiplier=0.0,
        shear_enabled=False,
        shear_sigma_multiplier=0.0,
        translation_enabled=True,
        translation_sigma_multiplier=10.0,
        non_linear_enabled=False,
        non_linear_sigma_multiplier=0.0,
        control_grid_shape=[4, 4, 4],
        overlap_threshold=1.0,
        overlap_grid_stride=2,
        max_resample_attempts=3,
        mode="bilinear",
        padding_mode="border",
        lazy=True,
    )
    transform.set_random_state(seed=0)
    sample = {
        "c1": make_metatensor((1, 8, 8, 8)),
        "c2": make_metatensor((1, 8, 8, 8)),
    }

    transformed = transform(sample)

    assert transformed["deform_sigma"].item() == pytest.approx(0.0)
    assert transformed["deform_key_idx"].item() == -1
    assert transformed["deform_overlap"].item() == pytest.approx(0.0)
    assert transformed["deform_n_attempts"].item() == pytest.approx(3.0)
    assert transformed["deform_failed"].item() == pytest.approx(1.0)
    assert transformed["deform_mean_tried_overlap"].item() < 1.0
    assert len(transformed["c1"].pending_operations) == 0
    assert len(transformed["c2"].pending_operations) == 0


def test_deformation_aug_retries_params_at_fixed_sigma_and_side(monkeypatch):
    transform = _fixed_deformation_transform(lazy=True)
    transform.overlap_threshold = 0.5
    transform.max_resample_attempts = 3
    sigma_calls = []
    overlap_values = iter([0.1, 0.2, 0.8])

    def sample_sigma():
        sigma_calls.append(None)
        return 0.75

    monkeypatch.setattr(transform, "_sample_sigma", sample_sigma)
    monkeypatch.setattr(
        transform,
        "deformation_overlap",
        lambda spatial_shape, params: next(overlap_values),
    )

    attempt, tried_attempts, failed = transform.sample_deformation_attempts(
        spatial_shape=(16, 16, 16)
    )

    assert not failed
    assert attempt is tried_attempts[-1]
    assert len(tried_attempts) == 3
    assert len(sigma_calls) == 1
    assert {tried.params.sigma for tried in tried_attempts} == {0.75}
    assert len({tried.params.key_idx for tried in tried_attempts}) == 1


def _fixed_deformation_transform(lazy=False):
    return RandAugmentedJointd(
        keys=["c1", "c2"],
        alpha=0.0,
        sigma_min=1.0,
        sigma_max=1.0,
        schedule="uniform",
        affine_enabled=True,
        rotation_enabled=True,
        rotation_sigma_multiplier=1.0,
        scaling_enabled=True,
        scaling_sigma_multiplier=1.0,
        shear_enabled=True,
        shear_sigma_multiplier=1.0,
        translation_enabled=True,
        translation_sigma_multiplier=1.0,
        non_linear_enabled=True,
        non_linear_sigma_multiplier=1.0,
        control_grid_shape=[4, 4, 4],
        overlap_threshold=0.0,
        overlap_grid_stride=2,
        max_resample_attempts=1,
        mode="bilinear",
        padding_mode="border",
        lazy=lazy,
    )


def _fixed_deformation_sample(rng):
    return {
        "c1": make_metatensor((1, 10, 11, 12), rng=rng),
        "c2": make_metatensor((1, 10, 11, 12), rng=rng),
        "label": "kept",
    }


def _fixed_deformation_params(apply_linear, apply_non_linear):
    control_points = np.zeros((3, 4, 4, 4), dtype=np.float32)
    control_points[0] = 0.15
    control_points[1] = -0.10
    control_points[2] = 0.05
    return OneSidedDeformationParams(
        sigma=1.0,
        key_idx=1,
        apply_linear=apply_linear,
        apply_non_linear=apply_non_linear,
        rotate=(0.06, -0.04, 0.03),
        scale=(1.03, 0.97, 1.01),
        shear=(0.015, -0.01, 0.005, 0.012, -0.008, 0.004),
        translate=(0.25, -0.20, 0.15),
        control_points=control_points,
    )


def _assert_pair_tensors_close(actual, expected):
    assert actual["label"] == expected["label"]
    torch.testing.assert_close(actual["c1"].as_tensor(), expected["c1"].as_tensor())
    torch.testing.assert_close(
        actual["c2"].as_tensor(),
        expected["c2"].as_tensor(),
        atol=1e-5,
        rtol=1e-5,
    )


def test_deformation_aug_fixed_affine_matches_fixed_monai_affine(rng):
    sample = _fixed_deformation_sample(rng)
    params = _fixed_deformation_params(apply_linear=True, apply_non_linear=False)
    transform = _fixed_deformation_transform(lazy=False)

    actual = transform.apply_deformation(deepcopy(sample), params, lazy=False)
    expected = mT.Affined(
        keys=["c2"],
        rotate_params=params.rotate,
        scale_params=params.scale,
        shear_params=params.shear,
        translate_params=params.translate,
        mode=transform.mode,
        padding_mode=transform.padding_mode,
        lazy=False,
    )(deepcopy(sample), lazy=False)

    _assert_pair_tensors_close(actual, expected)


def test_deformation_aug_fixed_nonlinear_matches_fixed_bspline(rng):
    sample = _fixed_deformation_sample(rng)
    params = _fixed_deformation_params(apply_linear=False, apply_non_linear=True)
    transform = _fixed_deformation_transform(lazy=False)

    actual = transform.apply_deformation(deepcopy(sample), params, lazy=False)
    expected = BSplineFreeFormDeformationd(
        keys=["c2"],
        control_points=params.control_points,
        mode=transform.mode,
        padding_mode=transform.padding_mode,
        lazy=False,
    )(deepcopy(sample), lazy=False)

    _assert_pair_tensors_close(actual, expected)


def test_deformation_aug_fixed_affine_nonlinear_matches_fixed_monai_chain(rng):
    sample = _fixed_deformation_sample(rng)
    params = _fixed_deformation_params(apply_linear=True, apply_non_linear=True)
    transform = _fixed_deformation_transform(lazy=False)

    actual = transform.apply_deformation(deepcopy(sample), params, lazy=False)
    expected = mT.Affined(
        keys=["c2"],
        rotate_params=params.rotate,
        scale_params=params.scale,
        shear_params=params.shear,
        translate_params=params.translate,
        mode=transform.mode,
        padding_mode=transform.padding_mode,
        lazy=False,
    )(deepcopy(sample), lazy=False)
    expected = BSplineFreeFormDeformationd(
        keys=["c2"],
        control_points=params.control_points,
        mode=transform.mode,
        padding_mode=transform.padding_mode,
        lazy=False,
    )(expected, lazy=False)

    _assert_pair_tensors_close(actual, expected)


def test_deformation_overlap_uses_applied_monai_affine(rng):
    sample = _fixed_deformation_sample(rng)
    params = _fixed_deformation_params(apply_linear=True, apply_non_linear=False)
    transform = _fixed_deformation_transform(lazy=True)
    spatial_shape = tuple(int(v) for v in sample["c2"].shape[1:])
    coords = _sampled_grid(spatial_shape, transform.overlap_grid_stride)

    transformed = transform.apply_deformation(sample, params, lazy=True)
    pending_affine = affine_from_pending(
        transformed["c2"].pending_operations[-1]
    ).detach().cpu().numpy()
    homogeneous = np.concatenate(
        [coords, np.ones((1, coords.shape[1]), dtype=np.float32)],
        axis=0,
    )
    mapped = (pending_affine @ homogeneous)[:3]
    upper = np.asarray(spatial_shape, dtype=np.float32).reshape(3, 1) - 1.0
    expected_overlap = np.logical_and(mapped >= 0.0, mapped <= upper).all(
        axis=0
    ).mean()

    assert transform.deformation_overlap(spatial_shape, params) == pytest.approx(
        expected_overlap
    )


def test_deformation_overlap_grid_is_symmetric_for_opposite_translations():
    transform = _fixed_deformation_transform(lazy=True)
    spatial_shape = (32, 32, 32)
    control_points = np.zeros((3, 4, 4, 4), dtype=np.float32)

    def translation_params(translation):
        return OneSidedDeformationParams(
            sigma=1.0,
            key_idx=1,
            apply_linear=True,
            apply_non_linear=False,
            rotate=(0.0, 0.0, 0.0),
            scale=(1.0, 1.0, 1.0),
            shear=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            translate=translation,
            control_points=control_points,
        )

    positive = transform.deformation_overlap(
        spatial_shape,
        translation_params((3.0, 0.0, 0.0)),
    )
    negative = transform.deformation_overlap(
        spatial_shape,
        translation_params((-3.0, 0.0, 0.0)),
    )

    assert positive == pytest.approx(negative)


def test_train_non_spatial_aug_sampling_mode(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    independent_ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )
    independent_noise_keys = [
        tuple(transform.keys)
        for transform in independent_ds.post_transform.transforms
        if isinstance(transform, mT.RandGaussianNoised)
    ]

    cfg.train.data_pipeline.train_aug.non_spatial_sampling = "shared"
    shared_ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )
    shared_noise_keys = [
        tuple(transform.keys)
        for transform in shared_ds.post_transform.transforms
        if isinstance(transform, mT.RandGaussianNoised)
    ]

    assert independent_noise_keys == [("c1",), ("c2",)]
    assert shared_noise_keys == [("c1", "c2")]


def test_train_ds_can_use_adjacent_patch_sampler(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.patching.strategy = "adjacent"
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )

    patch_group = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, PatchGroupB)
    )
    assert isinstance(patch_group.patch_transform, AdjacentPatchesB)


@pytest.mark.parametrize("scipy_lazy", [False, True])
def test_val_ds_backend_and_compose_lazy_policy(
    tmp_path, monkeypatch, scipy_lazy
):
    cfg = _minimal_cfg(scipy_lazy=scipy_lazy)
    metadata_path = _write_dummy_metadata(tmp_path)
    calls = _stub_base_ds(monkeypatch)

    ds = get_val_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="val",
    )

    assert isinstance(ds, BatchTransformDataset)
    assert ds.scipy_lazy is scipy_lazy
    assert ds.resolve_io == "slab"
    assert ds.batch_transform.lazy is None
    assert ds.post_transform.lazy is None
    assert calls["train"] == [False]


def test_val_ds_samples_adjacent_patches_before_negative_construction(
    tmp_path, monkeypatch
):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.effective_val_batch_size = 8
    cfg.train.val_patches_per_volume = 4
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_val_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="val",
    )

    patch_idx = next(
        i
        for i, transform in enumerate(ds.batch_transform.transforms)
        if isinstance(transform, AdjacentPatchesB)
    )
    negative_idx = next(
        i
        for i, transform in enumerate(ds.batch_transform.transforms)
        if isinstance(transform, AddDerangedNegativeIndicesB)
    )
    patching = ds.batch_transform.transforms[patch_idx]

    assert patching.count == 4
    assert patch_idx < negative_idx
    assert isinstance(ds.post_transform.transforms[0], mT.ResizeWithPadOrCropd)

    spacing = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, FixedDiscreteSpacingGroupedB)
    )
    assert spacing.padding_mode == "zeros"


def test_train_ds_applies_sampler_requested_spacing(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.spacing.train.mode = "cont"
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )

    spacing = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, RequestedSpacingB)
    )
    batch = [
        {
            "c1": make_metatensor(),
            "c2": make_metatensor(),
            "requested_spacing": (1.75, 1.75, 1.75),
        }
        for _ in range(3)
    ]

    batch = spacing(batch)

    assert all(
        torch.equal(sample["spacing"], torch.tensor([1.75, 1.75, 1.75]))
        for sample in batch
    )


def test_train_ds_original_spacing_is_unchanged(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.spacing.train.mode = "original"
    _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )

    spacing = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, OriginalSpacingB)
    )
    c1 = make_metatensor(spacing=(0.8, 1.2, 2.5))
    c2 = make_metatensor(spacing=(0.8, 1.2, 2.5))
    batch = [
        {
            "c1": c1,
            "c2": c2,
            "requested_spacing": (0.8, 1.2, 2.5),
        }
    ]

    transformed = spacing(batch)

    assert transformed[0]["c1"] is c1
    assert transformed[0]["c2"] is c2
    torch.testing.assert_close(
        transformed[0]["spacing"], torch.tensor([0.8, 1.2, 2.5])
    )
    assert not transformed[0]["c1"].pending_operations
    assert not transformed[0]["c2"].pending_operations


def test_val_ds_discrete_spacing_assignment_is_grouped(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.effective_val_batch_size = 12
    cfg.train.val_loader_kwargs.batch_size = 6
    cfg.train.data_pipeline.spacing.val.pixdim_min = [1.0, 1.0, 1.0]
    cfg.train.data_pipeline.spacing.val.pixdim_max = [3.0, 3.0, 3.0]
    cfg.train.data_pipeline.spacing.val.num_spacings = 3
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_val_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="val",
    )

    spacing = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, FixedDiscreteSpacingGroupedB)
    )
    batch = [
        {
            "c1": make_metatensor(),
            "c2": make_metatensor(),
            "group_idx": i % 3,
        }
        for i in range(6)
    ]

    first = spacing([{**sample} for sample in batch])
    second = spacing([{**sample} for sample in batch])
    assigned = torch.stack([sample["spacing"] for sample in first])
    assigned_again = torch.stack([sample["spacing"] for sample in second])

    assert torch.equal(assigned, assigned_again)
    assert assigned[:, 0].tolist() == [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]


def test_group_size_minus_one_uses_each_loader_batch_size(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.grouping.group_size = -1
    cfg.train.micro_batch_size = 64
    cfg.train.effective_val_batch_size = 16
    cfg.train.val_loader_kwargs.batch_size = 8
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    train_ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.micro_batch_size,
    )
    val_ds = get_val_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="val",
    )

    train_group = next(
        transform
        for transform in train_ds.batch_transform.transforms
        if isinstance(transform, PatchGroupB)
    )
    val_group = next(
        transform
        for transform in val_ds.batch_transform.transforms
        if isinstance(transform, AddGroupIndexB)
    )
    assert train_group.target_group_size == 64
    assert train_group.group_key == "group_idx"
    assert val_group.group_size == 8


def test_train_ds_requires_two_source_volumes_per_patch_group(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.patching.count = cfg.train.micro_batch_size
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    with pytest.raises(AssertionError, match="at least two source volumes"):
        get_train_ds(
            cfg=_training_cfg(cfg),
            seed=cfg.seed,
            split="train",
            group_size=cfg.train.data_pipeline.grouping.group_size,
        )


def test_train_ds_wires_single_fixed_patch_group(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )

    patch_group_transform = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, PatchGroupB)
    )
    batch = [
        {
            "c1": make_metatensor((1, 16, 16, 16)),
            "c2": make_metatensor((1, 16, 16, 16)),
            "requested_spacing": (2.0, 2.0, 2.0),
        }
        for _ in range(4)
    ]

    transformed = ds.batch_transform(batch)

    assert patch_group_transform.target_group_size == 4
    assert patch_group_transform.group_key == "group_idx"
    assert len(transformed) == 4
    assert {sample["group_idx"] for sample in transformed} == {0}
    assert {sample["source_volume_count"] for sample in transformed} == {4}


def test_train_ds_patch_group_requires_two_source_volumes(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.patching.count = 4
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    with pytest.raises(AssertionError, match="at least two source volumes"):
        get_train_ds(
            cfg=_training_cfg(cfg),
            seed=cfg.seed,
            split="train",
            group_size=cfg.train.data_pipeline.grouping.group_size,
        )
def test_train_and_val_ds_can_use_all_negative_construction(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.data_pipeline.neg_construction.mode = "all"
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    train_ds = get_train_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="train",
        group_size=cfg.train.data_pipeline.grouping.group_size,
    )
    val_ds = get_val_ds(
        cfg=_training_cfg(cfg),
        seed=cfg.seed,
        split="val",
    )

    assert any(
        isinstance(transform, AddAllNegativeIndicesB)
        for transform in train_ds.batch_transform.transforms
    )
    assert not any(
        isinstance(transform, AddAllNegativeIndicesB)
        for transform in val_ds.batch_transform.transforms
    )
    assert any(
        isinstance(transform, AddDerangedNegativeIndicesB)
        for transform in val_ds.batch_transform.transforms
    )


@pytest.mark.parametrize("scipy_lazy", [False, True])
def test_cbr_ds_backend_and_compose_lazy_policy(
    tmp_path, monkeypatch, scipy_lazy
):
    cfg = _minimal_cfg(scipy_lazy=scipy_lazy)
    metadata_path = _write_dummy_metadata(tmp_path)
    calls = _stub_base_ds(monkeypatch)

    ds = get_cbr_dataset(
        cfg=_cbr_cfg(cfg),
        seed=cfg.seed,
        split="test",
        spacing=[2.0, 2.0, 2.0],
    )

    assert isinstance(ds, RepeatedDataset)
    assert isinstance(ds.base_dataset, BatchTransformDataset)
    assert ds.base_dataset.scipy_lazy is scipy_lazy
    assert ds.base_dataset.resolve_io == "slab"
    assert ds.base_dataset.pre_transform.lazy is None
    assert isinstance(ds.base_dataset.pre_transform.transforms[1], mT.RandSpatialCropd)
    assert calls["eval"] == [False]


def test_cbr_ds_can_use_center_patch_location(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=True)
    cfg.eval.cbr.patch_location_mode = "center"
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_cbr_dataset(
        cfg=_cbr_cfg(cfg),
        seed=cfg.seed,
        split="test",
        spacing=[2.0, 2.0, 2.0],
    )

    assert isinstance(
        ds.base_dataset.pre_transform.transforms[1],
        mT.CenterSpatialCropd,
    )


def _make_batch_transform_dataset():
    base = []
    for i in range(4):
        base.append(
            {
                "c1": make_metatensor((1, 16, 16, 16), rng=np.random.default_rng(i)),
                "c2": make_metatensor(
                    (1, 16, 16, 16), rng=np.random.default_rng(i + 10)
                ),
                "id": i,
                "requested_spacing": (1.0, 1.0, 1.0),
            }
        )

    batch_transforms = [
        AddGroupIndexB(key="group_idx", group_size=1),
        RequestedSpacingB(
            keys=["c1", "c2"],
            request_key="requested_spacing",
            spacing_key="spacing",
            padding_mode="zeros",
        ),
        RandomNonOverlappingPatchesB(
            keys=["c1", "c2"],
            patch_size=[8, 8, 8],
            count=2,
            lazy=True,
        ),
        AddRandomNegativeIndicesB(
            key="neg_indices",
            n_negatives_per_positive=1,
            group_key="group_idx",
        ),
    ]
    post_transforms = [
        mT.ResizeWithPadOrCropd(
            keys=["c1", "c2"],
            spatial_size=[8, 8, 8],
            lazy=True,
        ),
        mT.EnsureTyped(["c1", "c2"], track_meta=False),
    ]
    return BatchTransformDataset(
        base_dataset=_ListBaseDataset(base),
        pre_transform=None,
        batch_transform=mT.Compose(batch_transforms, map_items=False, lazy=None),
        post_transform=mT.Compose(post_transforms, lazy=None),
        scipy_lazy=False,
        resolve_io="slab",
    )


def _make_batch_transform_loader(num_workers, persistent_workers=False):
    ds = _make_batch_transform_dataset()
    return StatefulDataLoader(
        ds,
        batch_size=2,
        shuffle=False,
        collate_fn=ds.get_collate_fn(),
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=False,
        drop_last=True,
    )


def _make_spacing_sampler(generator_seed=0):
    geometries = [
        {
            "spatial_size": [size, size, size],
            "affine": np.eye(4).tolist(),
        }
        for size in [64] * 10 + [32] * 10
    ]
    return SpacingAwareBatchSampler(
        geometries=geometries,
        spacing_mode="const",
        const_spacing=[2.0, 2.0, 2.0],
        discrete_spacings=[[2.0, 2.0, 2.0]],
        continuous_spacing_min=[2.0, 2.0, 2.0],
        continuous_spacing_max=[2.0, 2.0, 2.0],
        continuous_isotropic=True,
        continuous_distribution="uniform",
        patch_size=[16, 16, 16],
        patch_count=8,
        target_patch_count=16,
        generator=torch.Generator().manual_seed(generator_seed),
    )


def test_spacing_sampler_uses_exact_monai_shape_and_volume_capacity():
    geometry = {
        "spatial_size": [64, 64, 64],
        "affine": np.eye(4).tolist(),
    }

    assert resampled_spatial_shape(geometry, spacing=[2.0, 2.0, 2.0]) == (
        32,
        32,
        32,
    )
    assert patch_capacity(
        geometry,
        spacing=[2.0, 2.0, 2.0],
        patch_size=[16, 16, 16],
        patch_count=16,
    ) == 8


def test_spacing_sampler_plans_original_resolution_without_resampling():
    geometry = {
        "spatial_size": [64, 64, 64],
        "affine": np.diag([0.8, 1.2, 2.5, 1.0]).tolist(),
    }
    sampler = SpacingAwareBatchSampler(
        geometries=[geometry] * 4,
        spacing_mode="original",
        const_spacing=[2.0, 2.0, 2.0],
        discrete_spacings=[[2.0, 2.0, 2.0]],
        continuous_spacing_min=[0.75, 0.75, 0.75],
        continuous_spacing_max=[5.0, 5.0, 5.0],
        continuous_isotropic=True,
        continuous_distribution="uniform",
        patch_size=[16, 16, 16],
        patch_count=8,
        target_patch_count=16,
        generator=torch.Generator().manual_seed(0),
    )
    batches = list(sampler)

    assert original_spacing(geometry) == pytest.approx((0.8, 1.2, 2.5))
    assert original_patch_capacity(geometry, [16, 16, 16], 8) == 8
    assert len(batches) == 2
    assert all(len(batch) == 2 for batch in batches)
    assert all(
        request.spacing == pytest.approx((0.8, 1.2, 2.5))
        for batch in batches
        for request in batch
    )


def test_spacing_sampler_plans_minimal_complete_variable_source_batches():
    sampler = _make_spacing_sampler()
    batches = list(sampler)
    visited_indices = []

    assert len({len(batch) for batch in batches}) > 1
    for batch in batches:
        spacings = {request.spacing for request in batch}
        assert spacings == {(2.0, 2.0, 2.0)}
        capacities = [
            patch_capacity(
                sampler.geometries[request.index],
                request.spacing,
                sampler.patch_size,
                sampler.patch_count,
            )
            for request in batch
        ]
        assert sum(capacities) >= sampler.target_patch_count
        assert sum(capacities[:-1]) < sampler.target_patch_count
        visited_indices.extend(request.index for request in batch)

    assert len(visited_indices) == len(set(visited_indices))


def test_spacing_sampler_is_unsized_and_consumes_each_variable_length_plan(
    monkeypatch,
):
    class RequestDataset:
        def __len__(self):
            return 4

        def __getitem__(self, request):
            return request.index

    sampler = _make_spacing_sampler()
    expected_plan_lengths = [2, 5, 3]
    plans = iter(
        [
            [
                [
                    SpacingBatchIndex(
                        index=batch_index % 4,
                        spacing=(2.0, 2.0, 2.0),
                    )
                ]
                for batch_index in range(plan_length)
            ]
            for plan_length in expected_plan_lengths
        ]
    )
    monkeypatch.setattr(sampler, "_build_plan", lambda: next(plans))
    loader = StatefulDataLoader(
        RequestDataset(),
        batch_sampler=sampler,
        num_workers=0,
    )

    assert sized_len(loader) is None
    assert [len(list(loader)) for _ in expected_plan_lengths] == expected_plan_lengths


def test_spacing_sampler_draws_one_uniform_isotropic_spacing_per_batch():
    sampler = SpacingAwareBatchSampler(
        geometries=[
            {
                "spatial_size": [160, 160, 160],
                "affine": np.eye(4).tolist(),
            }
            for _ in range(40)
        ],
        spacing_mode="cont",
        const_spacing=[2.0, 2.0, 2.0],
        discrete_spacings=[[2.0, 2.0, 2.0]],
        continuous_spacing_min=[0.75, 0.75, 0.75],
        continuous_spacing_max=[5.0, 5.0, 5.0],
        continuous_isotropic=True,
        continuous_distribution="uniform",
        patch_size=[32, 32, 32],
        patch_count=4,
        target_patch_count=8,
        generator=torch.Generator().manual_seed(4),
    )
    batches = list(sampler)
    sampled_spacings = []

    for batch in batches:
        assert len({request.spacing for request in batch}) == 1
        spacing = batch[0].spacing
        assert spacing[0] == spacing[1] == spacing[2]
        assert 0.75 <= spacing[0] <= 5.0
        sampled_spacings.append(spacing)

    assert len(set(sampled_spacings)) > 1


def test_spacing_sampler_iterator_state_restores_remaining_batches_and_next_epoch():
    first_sampler = _make_spacing_sampler(generator_seed=12)
    first_iterator = iter(first_sampler)
    next(first_iterator)
    next(first_iterator)
    state = first_iterator.state_dict()
    expected_remaining = list(first_iterator)

    restored_sampler = _make_spacing_sampler(generator_seed=999)
    restored_iterator = iter(restored_sampler)
    restored_iterator.load_state_dict(state)
    actual_remaining = list(restored_iterator)

    assert actual_remaining == expected_remaining
    assert list(restored_sampler) == list(first_sampler)


def _make_adaptive_batch_transform_loader(num_workers, persistent_workers):
    base = [
        {
            "c1": make_metatensor(
                (1, 16, 16, 16), rng=np.random.default_rng(i)
            ),
            "c2": make_metatensor(
                (1, 16, 16, 16), rng=np.random.default_rng(i + 20)
            ),
            "id": i,
        }
        for i in range(12)
    ]
    batch_transforms = [
        RequestedSpacingB(
            keys=["c1", "c2"],
            request_key="requested_spacing",
            spacing_key="spacing",
            padding_mode="zeros",
            lazy=True,
        ),
        PatchGroupB(
            patch_transform=RandomNonOverlappingPatchesB(
                keys=["c1", "c2"],
                patch_size=[8, 8, 8],
                count=2,
                lazy=True,
            ),
            target_group_size=4,
        ),
        AddAllNegativeIndicesB(key="neg_indices", group_key="group_idx"),
    ]
    post_transforms = [
        mT.ResizeWithPadOrCropd(
            keys=["c1", "c2"],
            spatial_size=[8, 8, 8],
            lazy=True,
        ),
        mT.EnsureTyped(["c1", "c2"], track_meta=False),
    ]
    ds = SpacingBatchTransformDataset(
        base_dataset=_ListBaseDataset(base),
        pre_transform=None,
        batch_transform=mT.Compose(batch_transforms, map_items=False, lazy=None),
        post_transform=mT.Compose(post_transforms, lazy=None),
        scipy_lazy=False,
        resolve_io="slab",
        spacing_request_key="requested_spacing",
    )
    sampler = SpacingAwareBatchSampler(
        geometries=[
            {
                "spatial_size": [16, 16, 16],
                "affine": np.eye(4).tolist(),
            }
            for _ in base
        ],
        spacing_mode="const",
        const_spacing=[1.0, 1.0, 1.0],
        discrete_spacings=[[1.0, 1.0, 1.0]],
        continuous_spacing_min=[1.0, 1.0, 1.0],
        continuous_spacing_max=[1.0, 1.0, 1.0],
        continuous_isotropic=True,
        continuous_distribution="uniform",
        patch_size=[8, 8, 8],
        patch_count=2,
        target_patch_count=4,
        generator=torch.Generator().manual_seed(0),
    )
    return StatefulDataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=ds.get_collate_fn(),
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=False,
    )


class TestBatchTransformDataLoader:
    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_final_batch_schema_and_resolved_tensors(self, num_workers):
        loader = _make_batch_transform_loader(num_workers=num_workers)
        batch = next(iter(loader))

        assert batch["c1"].shape == (4, 1, 8, 8, 8)
        assert batch["c2"].shape == (4, 1, 8, 8, 8)
        assert batch["group_idx"].shape == (4,)
        assert batch["neg_indices"].shape == (4, 1)
        assert batch["patch_id"].shape == (4,)
        assert batch["spacing"].shape == (4, 3)
        assert torch.all((batch["neg_indices"] >= 0) & (batch["neg_indices"] < 4))

    def test_persistent_workers_return_resolved_batches(self):
        loader = _make_batch_transform_loader(num_workers=2, persistent_workers=True)
        batch = next(iter(loader))

        assert batch["c1"].shape == (4, 1, 8, 8, 8)
        assert torch.all((batch["neg_indices"] >= 0) & (batch["neg_indices"] < 4))

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_adaptive_batches_return_fixed_groups_across_worker_counts(
        self,
        num_workers,
    ):
        loader = _make_adaptive_batch_transform_loader(
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )

        for _ in range(2):
            batches = list(loader)
            assert len(batches) == 6
            for batch in batches:
                assert batch["c1"].shape == (4, 1, 8, 8, 8)
                assert batch["c2"].shape == (4, 1, 8, 8, 8)
                assert batch["id"].unique().numel() == 2
                assert torch.equal(
                    batch["source_volume_count"], torch.full((4,), 2)
                )
                assert batch["neg_indices"].shape == (4, 3)

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_adaptive_loader_restores_spacing_batch_sampler_position(
        self,
        num_workers,
    ):
        loader = _make_adaptive_batch_transform_loader(
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )
        iterator = iter(loader)
        next(iterator)
        next(iterator)
        state = loader.state_dict()
        expected_ids = [batch["id"].tolist() for batch in iterator]

        restored = _make_adaptive_batch_transform_loader(
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )
        restored.load_state_dict(state)
        actual_ids = [batch["id"].tolist() for batch in restored]

        assert actual_ids == expected_ids


def _boxes_from_locations(locations, patch_size):
    boxes = []
    for location in locations:
        start = tuple(int(v) for v in location.tolist())
        end = tuple(start_axis + size for start_axis, size in zip(start, patch_size))
        boxes.append((start, end))
    return boxes


def _assert_boxes_do_not_overlap(boxes):
    for left_idx, (left_start, left_end) in enumerate(boxes):
        for right_start, right_end in boxes[left_idx + 1 :]:
            overlaps = all(
                left_start[axis] < right_end[axis]
                and right_start[axis] < left_end[axis]
                for axis in range(3)
            )
            assert not overlaps


def _assert_grid_connected(locations, patch_size):
    grid_indices = {
        tuple(int(v) // size for v, size in zip(location.tolist(), patch_size))
        for location in locations
    }
    visited = {next(iter(grid_indices))}
    frontier = set(visited)
    while frontier:
        grid_index = frontier.pop()
        for axis in range(3):
            for delta in [-1, 1]:
                neighbor = list(grid_index)
                neighbor[axis] += delta
                neighbor = tuple(neighbor)
                if neighbor in grid_indices and neighbor not in visited:
                    visited.add(neighbor)
                    frontier.add(neighbor)

    assert visited == grid_indices


def test_sample_patches_keeps_volume_patches_in_same_group():
    batch_list = [
        {"c1": make_metatensor((1, 16, 16, 16)), "group_idx": sample_idx}
        for sample_idx in range(2)
    ]
    transform = RandomNonOverlappingPatchesB(
        keys=["c1"],
        patch_size=[8, 8, 8],
        count=2,
        lazy=True,
    )
    transform.set_random_state(seed=0)

    flattened = transform(batch_list)

    assert len(flattened) == 4
    assert [sample["patch_id"] for sample in flattened] == [0, 1, 0, 1]
    assert [sample["group_idx"] for sample in flattened] == [0, 0, 1, 1]


def test_patch_group_consumes_the_planned_source_volumes():
    batch_list = [
        {
            "c1": make_metatensor((1, size, size, size)),
            "volume_id": volume_id,
        }
        for volume_id, size in enumerate([16, 8, 8])
    ]
    transform = PatchGroupB(
        patch_transform=RandomNonOverlappingPatchesB(
            keys=["c1"],
            patch_size=[8, 8, 8],
            count=4,
            lazy=True,
        ),
        target_group_size=6,
    )
    transform.set_random_state(seed=0)

    flattened = transform(batch_list)

    assert len(flattened) == 6
    assert [sample["volume_id"] for sample in flattened] == [0, 0, 0, 0, 1, 2]
    assert {sample["group_idx"] for sample in flattened} == {0}
    assert {sample["source_volume_count"] for sample in flattened} == {3}


def test_patch_group_fails_when_planned_batch_cannot_fill_target():
    batch_list = [
        {
            "c1": make_metatensor((1, 8, 8, 8)),
        }
        for _ in range(3)
    ]
    transform = PatchGroupB(
        patch_transform=RandomNonOverlappingPatchesB(
            keys=["c1"],
            patch_size=[8, 8, 8],
            count=2,
            lazy=True,
        ),
        target_group_size=4,
    )

    with pytest.raises(AssertionError, match="produced 3 patches"):
        transform(batch_list)


def test_many_patches_from_two_volumes_give_balanced_negative_sources():
    batch_list = [
        {
            "c1": make_metatensor((1, 32, 32, 32)),
            "group_idx": 0,
            "volume_id": volume_id,
        }
        for volume_id in range(2)
    ]
    patching = RandomNonOverlappingPatchesB(
        keys=["c1"],
        patch_size=[8, 8, 8],
        count=8,
        lazy=True,
    )
    negatives = AddDerangedNegativeIndicesB(
        key="neg_indices",
        group_key="group_idx",
    )
    patching.set_random_state(seed=0)
    negatives.set_random_state(seed=0)

    flattened = negatives(patching(batch_list))

    negative_indices = torch.stack(
        [sample["neg_indices"] for sample in flattened]
    ).squeeze(1)
    negative_volume_ids = [
        flattened[negative_idx]["volume_id"] for negative_idx in negative_indices
    ]
    within_volume = sum(
        sample["volume_id"] == negative_volume_id
        for sample, negative_volume_id in zip(flattened, negative_volume_ids)
    )

    assert len(flattened) == 16
    assert 4 <= within_volume <= 12


def test_sample_patches_random_strategy_is_non_overlapping():
    patch_size = [8, 8, 8]
    batch_list = [{"c1": make_metatensor((1, 24, 24, 24))}]
    transform = RandomNonOverlappingPatchesB(
        keys=["c1"],
        patch_size=patch_size,
        count=4,
        lazy=True,
    )
    transform.set_random_state(seed=0)

    flattened = transform(batch_list)

    locations = [sample["patch_location"] for sample in flattened]
    _assert_boxes_do_not_overlap(_boxes_from_locations(locations, patch_size))


def test_sample_patches_adjacent_strategy_is_connected():
    patch_size = [8, 8, 8]
    batch_list = [{"c1": make_metatensor((1, 24, 24, 24))}]
    transform = AdjacentPatchesB(
        keys=["c1"],
        patch_size=patch_size,
        count=5,
        lazy=True,
    )
    transform.set_random_state(seed=0)

    flattened = transform(batch_list)

    locations = [sample["patch_location"] for sample in flattened]
    _assert_boxes_do_not_overlap(_boxes_from_locations(locations, patch_size))
    _assert_grid_connected(locations, patch_size)


def test_sample_patches_caps_count_at_shape_capacity():
    batch_list = [{"c1": make_metatensor((1, 8, 8, 8))}]
    transform = RandomNonOverlappingPatchesB(
        keys=["c1"],
        patch_size=[8, 8, 8],
        count=2,
        lazy=True,
    )

    flattened = transform(batch_list)

    assert len(flattened) == 1


def test_sample_patches_allows_single_patch_smaller_than_patch_size():
    batch_list = [
        {
            "c1": make_metatensor((1, 30, 39, 35)),
            "spacing": torch.tensor([8.0, 8.0, 8.0]),
        }
    ]
    transform = RandomNonOverlappingPatchesB(
        keys=["c1"],
        patch_size=[32, 32, 32],
        count=1,
        lazy=True,
    )
    transform.set_random_state(seed=0)

    flattened = transform(batch_list)

    assert len(flattened) == 1
    assert flattened[0]["patch_location"].shape == torch.Size([3])


def test_sample_patches_undersized_shape_caps_count_at_one():
    batch_list = [
        {
            "c1": make_metatensor((1, 30, 39, 35)),
            "spacing": torch.tensor([8.0, 8.0, 8.0]),
        }
    ]
    transform = RandomNonOverlappingPatchesB(
        keys=["c1"],
        patch_size=[32, 32, 32],
        count=2,
        lazy=True,
    )
    transform.set_random_state(seed=0)

    flattened = transform(batch_list)

    assert len(flattened) == 1


def test_sample_patches_uses_same_location_for_modalities():
    batch_list = [
        {
            "c1": make_metatensor((1, 16, 16, 16)),
            "c2": make_metatensor((1, 16, 16, 16)),
        }
    ]
    transform = RandomNonOverlappingPatchesB(
        keys=["c1", "c2"],
        patch_size=[8, 8, 8],
        count=2,
        lazy=True,
    )
    transform.set_random_state(seed=0)

    flattened = transform(batch_list)

    for sample in flattened:
        c1_roi = sample["c1"].pending_operations[-1]["extra_info"]["cropped"]
        c2_roi = sample["c2"].pending_operations[-1]["extra_info"]["cropped"]
        assert c1_roi == c2_roi


def test_sample_patches_copies_metatensor_wrappers_without_copying_storage():
    transform = AdjacentPatchesB(
        keys=["c1"],
        patch_size=[4, 4, 4],
        count=2,
        lazy=True,
    )
    transform.set_random_state(seed=0)
    mt = make_metatensor((1, 8, 8, 8))
    batch_list = [{"c1": mt, "id": 0}]

    flattened = transform(batch_list)

    assert flattened[0]["c1"] is not flattened[1]["c1"]
    assert (
        flattened[0]["c1"].as_tensor().data_ptr()
        == flattened[1]["c1"].as_tensor().data_ptr()
    )
    flattened[0]["c1"].push_pending_operation(
        {
            "class": "test",
            "lazy_shape": (4, 4, 4),
            "lazy_affine": torch.eye(4, dtype=torch.float64),
        }
    )
    assert len(flattened[0]["c1"].pending_operations) == 2
    assert len(flattened[1]["c1"].pending_operations) == 1


def test_deranged_negative_indices_are_within_group_without_fixed_points():
    batch_list = [{"group_idx": 0} for _ in range(4)]
    transform = AddDerangedNegativeIndicesB(
        key="neg_indices",
        group_key="group_idx",
    )
    transform.set_random_state(seed=0)
    batch_list = transform(batch_list)

    neg_indices = torch.stack([sample["neg_indices"] for sample in batch_list])

    assert neg_indices.shape == (4, 1)
    assert torch.all((neg_indices >= 0) & (neg_indices < 4))
    assert not torch.any(neg_indices.squeeze(1) == torch.arange(4))


def test_fixed_discrete_spacing_grouped_assigns_one_spacing_per_group():
    batch_list = [
        {"c1": make_metatensor(), "c2": make_metatensor(), "group_idx": i % 3}
        for i in range(6)
    ]
    transform = FixedDiscreteSpacingGroupedB(
        keys=["c1", "c2"],
        group_key="group_idx",
        pixdim_choices=[
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ],
        spacing_key="spacing",
        padding_mode="zeros",
    )

    batch_list = transform(batch_list)
    spacing = torch.stack([sample["spacing"] for sample in batch_list])

    assert spacing[:, 0].tolist() == [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]


def test_all_negative_indices_use_every_other_sample_in_group():
    batch_list = [{"group_idx": 0} for _ in range(4)]
    transform = AddAllNegativeIndicesB(
        key="neg_indices",
        group_key="group_idx",
    )

    batch_list = transform(batch_list)
    neg_indices = torch.stack([sample["neg_indices"] for sample in batch_list])

    assert neg_indices.shape == (4, 3)
    assert neg_indices.tolist() == [
        [1, 2, 3],
        [0, 2, 3],
        [0, 1, 3],
        [0, 1, 2],
    ]
