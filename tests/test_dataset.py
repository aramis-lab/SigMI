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
from monai.utils import TraceKeys
from monai_npy.nonlinear import BSplineFreeFormDeformationd
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, default_collate
from torchdata.stateful_dataloader import StatefulDataLoader

from monai_npy.backend import ScipyLazyBackend
from monai_npy.dataset import MemmappedPersistentDataset
from tests.conftest import make_metatensor
from data.batch_transform import (
    AddDerangementPartnerIndicesB,
    ApplySampleTransformsB,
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
    AdjacentPatchesB,
    MicroBatchPatchesB,
    OriginalSpacingB,
    OneSidedDeformationParams,
    RandomNonOverlappingPatchesB,
    RequestedSpacingB,
    RandOneSidedPairDeformationd,
    MixupB,
    _sample_mixup_alphas,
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
                    "patching": {
                        "count": 2,
                        "strategy": "random_non_overlapping",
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
                            "padding_mode": "${...padding.resampling_mode}",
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
                "val_micro_batch_size": 4,
                "val_patches_per_volume": 2,
                "mixup": {
                    "enabled": False,
                    "distribution": "uniform",
                    "alpha_min": 0.0,
                    "alpha_max": 1.0,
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
            "mode": "per_variant",
        },
    }
    cfg.data.data_pipeline = cfg.data.processing
    del cfg.data.processing
    return cfg


def _training_cfg(cfg):
    return cfg.train


def _cbr_cfg(cfg):
    cfg.eval.cbr.data = cfg.data
    cfg.eval.cbr.patch_size = cfg.data.data_pipeline.patch_size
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
                "sample_variants": {
                    "enabled": False,
                    "required_modalities": [],
                },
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
                        "mode": "per_variant",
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
                "sample_variants": {
                    "enabled": False,
                    "required_modalities": [],
                },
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
                        "mode": "per_variant",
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


def test_sampling_geometry_is_derived_without_header_metadata(tmp_path):
    image_path = tmp_path / "sample.nii.gz"
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    nib.save(
        nib.Nifti1Image(np.zeros((8, 9, 10), dtype=np.float32), affine),
        image_path,
    )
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
            "root_dir": str(tmp_path),
            "categories": [{"name": "default", "enabled": True}],
            "modalities": [
                {"name": "c1", "mask_format": "none"},
                {"name": "c2", "mask_format": "none"},
            ],
            "modality_sampling": {"c1": ["c1"], "c2": ["c2"]},
            "sample_variants": {
                "enabled": False,
                "required_modalities": [],
            },
            "limit_samples": {"train": None},
            "preprocessing": {
                "foreground_mask": {"source_key": "c2"},
                "crop_foreground": {"enabled": False, "mode": "per_variant"},
            },
        }
    )

    metadata = json.loads(metadata_path.read_text())
    metadata["categories"]["default"]["splits"]["train"]["samples"][0][
        "modality_relfiles"
    ]["c2"] = "sample.nii.gz"
    metadata_path.write_text(json.dumps(metadata))

    assert get_sampling_geometries(cfg, seed=0, split="train") == [
        [_sampling_geometry(nib.load(image_path))]
    ]


def test_sampling_geometries_keep_each_logical_sample_variant(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    geometry_a = {"spatial_size": [12, 13, 14], "affine": np.eye(4).tolist()}
    geometry_b = {"spatial_size": [15, 16, 17], "affine": np.eye(4).tolist()}
    for prefix, geometry in (("a", geometry_a), ("b", geometry_b)):
        image = nib.Nifti1Image(
            np.zeros(geometry["spatial_size"], dtype=np.float32),
            np.eye(4),
        )
        nib.save(image, tmp_path / f"{prefix}_flair.nii.gz")
        nib.save(image, tmp_path / f"{prefix}_us.nii.gz")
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
                                        "variant": "a",
                                        "modality_relfiles": {
                                            "flair": "a_flair.nii.gz",
                                            "us": "a_us.nii.gz",
                                        },
                                    },
                                    {
                                        "id": 0,
                                        "orig_id": "sample",
                                        "category": "default",
                                        "variant": "b",
                                        "modality_relfiles": {
                                            "flair": "b_flair.nii.gz",
                                            "us": "b_us.nii.gz",
                                        },
                                    },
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
            "root_dir": str(tmp_path),
            "metadata": {
                "file": str(metadata_path),
                "generate": False,
                "force_overwrite": False,
            },
            "categories": [{"name": "default", "enabled": True}],
            "modalities": [
                {"name": "flair", "mask_format": "none"},
                {"name": "us", "mask_format": "none"},
            ],
            "modality_sampling": {"c1": ["flair"], "c2": ["us"]},
            "sample_variants": {
                "enabled": True,
                "required_modalities": [],
            },
            "limit_samples": {"train": None},
            "preprocessing": {
                "foreground_mask": {"source_key": "us"},
                "crop_foreground": {"enabled": False, "mode": "per_variant"},
            },
        }
    )

    assert get_sampling_geometries(cfg, seed=0, split="train") == [
        [geometry_a, geometry_b]
    ]

    cfg.modality_sampling = {
        "cross_variant_probability": 1.0,
        "single_variant": {"c1": ["flair"], "c2": ["us"]},
        "cross_variant": {"c1": ["us"], "c2": ["us"]},
    }
    with pytest.raises(
        AssertionError,
        match="cross_variant sampling requires identical variant geometry",
    ):
        get_sampling_geometries(cfg, seed=0, split="train")


def test_variant_intersection_crop_uses_one_registered_foreground_box(tmp_path):
    affine_a = np.eye(4)
    affine_b = np.eye(4)
    affine_b[:3, 3] = [-1.0, 1.0, 0.0]
    shape_a = (10, 12, 14)
    shape_b = (12, 11, 13)
    flair_a = np.ones(shape_a, dtype=np.float32)
    flair_b = np.ones(shape_b, dtype=np.float32)
    us_a = np.zeros(shape_a, dtype=np.float32)
    us_b = np.zeros(shape_b, dtype=np.float32)
    us_a[1:9, 2:10, 3:12] = 1.0
    us_b[3:11, 1:9, 2:10] = 1.0
    for name, array, affine in (
        ("a_flair", flair_a, affine_a),
        ("a_us", us_a, affine_a),
        ("b_flair", flair_b, affine_b),
        ("b_us", us_b, affine_b),
    ):
        nib.save(nib.Nifti1Image(array, affine), tmp_path / f"{name}.nii.gz")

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
                                        "variant": "a",
                                        "modality_relfiles": {
                                            "flair": "a_flair.nii.gz",
                                            "us": "a_us.nii.gz",
                                        },
                                    },
                                    {
                                        "id": 0,
                                        "orig_id": "sample",
                                        "category": "default",
                                        "variant": "b",
                                        "modality_relfiles": {
                                            "flair": "b_flair.nii.gz",
                                            "us": "b_us.nii.gz",
                                        },
                                    },
                                ]
                            }
                        }
                    }
                }
            }
        )
    )
    cfg = OmegaConf.create(
        {
            "root_dir": str(tmp_path),
            "cache": {"dir": str(tmp_path / "cache")},
            "backend": {"scipy_lazy": False, "resolve_io": "full"},
            "metadata": {
                "file": str(metadata_path),
                "generate": False,
                "force_overwrite": False,
            },
            "categories": [{"name": "default", "enabled": True}],
            "modalities": [
                {"name": "flair", "mask_format": "none"},
                {"name": "us", "mask_format": "none"},
            ],
            "modality_sampling": {
                "cross_variant_probability": 1.0,
                "single_variant": {"c1": ["flair"], "c2": ["us"]},
                "cross_variant": {"c1": ["us"], "c2": ["us"]},
            },
            "sample_variants": {
                "enabled": True,
                "required_modalities": [],
            },
            "limit_samples": {"train": None},
            "preprocessing": {
                "foreground_mask": {
                    "source_key": "us",
                    "apply_to_images": False,
                },
                "crop_foreground": {
                    "enabled": True,
                    "margin": 0,
                    "mode": "variant_intersection",
                },
            },
        }
    )

    geometries = get_sampling_geometries(cfg, seed=0, split="train")
    dataset, _ = get_persistent_dataset(
        cfg,
        seed=0,
        split="train",
        resample_each_access=False,
    )
    sample = dataset.get_variant(index=0, variant_index=0)
    expected_affine = np.eye(4)
    expected_affine[:3, 3] = [2.0, 2.0, 3.0]

    assert [geometry["spatial_size"] for geometry in geometries[0]] == [
        [7, 8, 7],
        [7, 8, 7],
    ]
    np.testing.assert_allclose(geometries[0][0]["affine"], expected_affine)
    np.testing.assert_allclose(geometries[0][1]["affine"], expected_affine)
    assert list(sample["c1"].shape[1:]) == [7, 8, 7]
    assert list(sample["c2"].shape[1:]) == [7, 8, 7]
    np.testing.assert_allclose(sample["c1"].affine.numpy(), expected_affine)
    np.testing.assert_allclose(sample["c2"].affine.numpy(), expected_affine)


def test_cropped_sampling_geometry_matches_pre_cache_dataset(tmp_path):
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    c1 = np.ones((10, 11, 12), dtype=np.float32)
    us = np.zeros_like(c1)
    us[1:7, 2:8, 3:9] = 1.0
    nib.save(nib.Nifti1Image(c1, affine), tmp_path / "sample_c1.nii.gz")
    nib.save(nib.Nifti1Image(us, affine), tmp_path / "sample_us.nii.gz")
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
                                        "modality_relfiles": {
                                            "c1": "sample_c1.nii.gz",
                                            "us": "sample_us.nii.gz",
                                        },
                                    }
                                ]
                            }
                        }
                    }
                }
            }
        )
    )
    cfg = OmegaConf.create(
        {
            "root_dir": str(tmp_path),
            "cache": {"dir": str(tmp_path / "cache")},
            "backend": {"scipy_lazy": False, "resolve_io": "full"},
            "metadata": {
                "file": str(metadata_path),
                "generate": False,
                "force_overwrite": False,
            },
            "categories": [{"name": "default", "enabled": True}],
            "modalities": [
                {"name": "c1", "mask_format": "none"},
                {"name": "us", "mask_format": "none"},
            ],
            "modality_sampling": {"c1": ["c1"], "c2": ["us"]},
            "sample_variants": {
                "enabled": False,
                "required_modalities": [],
            },
            "limit_samples": {"train": None},
            "preprocessing": {
                "foreground_mask": {
                    "source_key": "us",
                    "apply_to_images": False,
                },
                "crop_foreground": {
                    "enabled": True,
                    "margin": 0,
                    "mode": "per_variant",
                },
            },
        }
    )

    geometries = get_sampling_geometries(cfg, seed=0, split="train")
    dataset, _ = get_persistent_dataset(
        cfg,
        seed=0,
        split="train",
        resample_each_access=False,
    )
    sample = dataset.get_variant(index=0, variant_index=0)

    assert geometries[0][0]["spatial_size"] == [6, 6, 6]
    assert geometries[0][0]["spatial_size"] == list(sample["c1"].shape[1:])
    np.testing.assert_allclose(
        geometries[0][0]["affine"],
        sample["c1"].affine.numpy(),
    )
    assert original_patch_capacity(
        geometries[0][0],
        patch_size=[3, 3, 3],
        patch_count=16,
    ) == 8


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


def test_upenn_gbm_config_loads_baseline_t1_t2_and_brain_mask(tmp_path):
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
                "sample_variants": {
                    "enabled": False,
                    "required_modalities": [],
                },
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
    assert "size_stats" not in metadata
    assert "size_stats" not in metadata["categories"]["default"]
    assert samples[0]["orig_id"] == "UPENN-GBM-00001"
    assert "spatial_size" not in samples[0]
    assert "sampling_geometry" not in samples[0]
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
            "sample_variants": {
                "enabled": True,
                "required_modalities": [],
            },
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
            "sample_variants": {
                "enabled": True,
                "required_modalities": [],
            },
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


def test_modality_rows_filter_variants_by_required_source_modalities(tmp_path):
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
                                    "us": "flair_us.nii.gz",
                                },
                            },
                            {
                                "id": 3,
                                "orig_id": "case",
                                "category": "default",
                                "variant": "T2",
                                "modality_relfiles": {
                                    "t2": "t2.nii.gz",
                                    "us": "t2_us.nii.gz",
                                },
                            },
                            {
                                "id": 3,
                                "orig_id": "case",
                                "category": "default",
                                "variant": "FLAIR-T2",
                                "modality_relfiles": {
                                    "flair": "flair_t2_flair.nii.gz",
                                    "t2": "flair_t2_t2.nii.gz",
                                    "us": "flair_t2_us.nii.gz",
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
            "sample_variants": {
                "enabled": True,
                "required_modalities": ["t2"],
            },
            "modalities": [
                {"name": "flair"},
                {"name": "t2"},
                {"name": "us"},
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
            "c2": ["us"],
        },
    )

    assert len(rows_by_sample) == 1
    assert [row["variant"] for row in rows_by_sample[0]] == ["T2", "FLAIR-T2"]
    assert {"flair", "t2"}.issubset(rows_by_sample[0][1])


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

    forced_sample = dataset.get_variant(index=0, variant_index=1)
    assert forced_sample["variant"] == "b"
    assert base_dataset.calls[-1][0] == 1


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
    assert dataset.get_variant(index=0, variant_index=0)["variant"] == "a"
    assert dataset.get_variant(index=0, variant_index=1)["variant"] == "b"


def test_cross_variant_sampling_uses_distinct_variants_and_configured_modalities():
    class TrackingDataset:
        def __init__(self):
            self.calls = []
            self.samples = [
                {
                    "flair": torch.tensor([1.0]),
                    "us_0p3": torch.tensor([2.0]),
                    "variant": "a",
                    "id": 4,
                },
                {
                    "t1": torch.tensor([3.0]),
                    "us_0p3": torch.tensor([4.0]),
                    "variant": "b",
                    "id": 4,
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
                    "modalities": ["flair", "us_0p3"],
                },
                {
                    "index": 1,
                    "variant": "b",
                    "modalities": ["t1", "us_0p3"],
                },
            ]
        ],
        modality_subsets={"c1": ["flair", "t1"], "c2": ["us_0p3"]},
        cross_variant_probability=1.0,
        cross_variant_subsets={"c1": ["us_0p3"], "c2": ["us_0p3"]},
        extra_tensor_keys=[],
        resample_each_access=True,
        seed=5,
    )

    sample = dataset.get_variant(index=0, variant_index=0)

    assert sample["c1"].item() == 2.0
    assert sample["c2"].item() == 4.0
    assert sample["modality_c1"] == "us_0p3"
    assert sample["modality_c2"] == "us_0p3"
    assert sample["variant"] == "a"
    assert sample["variant_c1"] == "a"
    assert sample["variant_c2"] == "b"
    assert base_dataset.calls == [(0, ["us_0p3"]), (1, ["us_0p3"])]


def test_static_cross_variant_selection_is_frozen_per_anchor_variant():
    class FailingRandomChoice:
        def __call__(self, items):
            raise AssertionError("static selections must not sample during access")

    class TrackingDataset:
        def get_item(self, index, tensor_keys):
            return {
                "us": torch.tensor([float(index)]),
                "variant": ["a", "b"][index],
            }

    dataset = VariantDataset(
        base_dataset=TrackingDataset(),
        sample_variants=[
            [
                {"index": 0, "variant": "a", "modalities": ["mri", "us"]},
                {"index": 1, "variant": "b", "modalities": ["mri", "us"]},
            ]
        ],
        modality_subsets={"c1": ["mri"], "c2": ["us"]},
        cross_variant_probability=1.0,
        cross_variant_subsets={"c1": ["us"], "c2": ["us"]},
        extra_tensor_keys=[],
        resample_each_access=False,
        seed=5,
    )
    dataset.transform = FailingRandomChoice()

    first = dataset.get_variant(index=0, variant_index=0)
    second = dataset.get_variant(index=0, variant_index=0)

    assert (first["variant_c1"], first["variant_c2"]) == ("a", "b")
    assert (second["variant_c1"], second["variant_c2"]) == ("a", "b")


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

    def get_variant(self, index, variant_index):
        assert variant_index == 0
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
    cfg.train.mixup.enabled = True
    metadata_path = _write_dummy_metadata(tmp_path)
    calls = _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
    )

    assert isinstance(ds, BatchTransformDataset)
    assert ds.scipy_lazy is scipy_lazy
    assert ds.resolve_io == "slab"
    assert ds.batch_transform.lazy is None
    batch_transforms = ds.batch_transform.transforms
    add_partners = next(
        transform
        for transform in batch_transforms
        if isinstance(transform, AddDerangementPartnerIndicesB)
    )
    sample_transforms = next(
        transform
        for transform in batch_transforms
        if isinstance(transform, ApplySampleTransformsB)
    )
    mixup = next(
        transform
        for transform in batch_transforms
        if isinstance(transform, MixupB)
    )
    assert add_partners.group_key == "id"
    assert add_partners.partner_index_key == "mixup_partner_index"
    assert batch_transforms.index(add_partners) < batch_transforms.index(
        sample_transforms
    )
    assert batch_transforms.index(sample_transforms) < batch_transforms.index(mixup)
    assert isinstance(ds.post_transform, RandomEllipsoidalMaskingd)
    assert calls["train"] == [True]


def test_train_aug_keeps_spatial_aug_lazy_until_intensity_aug(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
    )

    transforms = next(
        transform.transforms
        for transform in ds.batch_transform.transforms
        if isinstance(transform, ApplySampleTransformsB)
    )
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


def test_derangement_partners_and_mixup_use_passed_keys():
    add_partners = AddDerangementPartnerIndicesB(
        group_key="source",
        partner_index_key="partner_index",
    )
    transform = MixupB(
        keys=["image"],
        alpha_key="alpha",
        partner_index_key="partner_index",
        enabled=True,
        distribution="uniform",
        alpha_min=0.25,
        alpha_max=0.25,
    )
    samples = [
        {
            "image": torch.tensor([value], dtype=torch.float32),
            "source": source,
        }
        for value, source in (
            (10.0, 1),
            (20.0, 1),
            (30.0, 2),
            (40.0, 2),
            (50.0, 3),
        )
    ]

    partnered = add_partners(samples)
    mixed = transform(partnered)

    torch.testing.assert_close(
        torch.stack([sample["image"] for sample in mixed]),
        torch.tensor([[17.5], [12.5], [37.5], [32.5], [50.0]]),
    )
    assert [sample["partner_index"].item() for sample in mixed] == [
        1,
        0,
        3,
        2,
        4,
    ]
    torch.testing.assert_close(
        torch.stack([sample["alpha"] for sample in mixed]),
        torch.tensor([0.25, 0.25, 0.25, 0.25, 1.0]),
    )


def test_disabled_mixup_keeps_values_without_a_partner():
    transform = MixupB(
        keys=["image"],
        alpha_key="alpha",
        partner_index_key="partner_index",
        enabled=False,
        distribution="uniform",
        alpha_min=0.0,
        alpha_max=1.0,
    )
    samples = [
        {"image": torch.tensor([10.0])},
        {"image": torch.tensor([20.0])},
    ]

    mixed = transform(samples)

    torch.testing.assert_close(mixed[0]["image"], samples[0]["image"])
    torch.testing.assert_close(mixed[1]["image"], samples[1]["image"])
    assert [sample["alpha"].item() for sample in mixed] == [1.0, 1.0]
    assert [sample["partner_index"].item() for sample in mixed] == [0, 1]


def test_log_uniform_mixup_samples_partner_weight_uniformly_in_log_space():
    actual = _sample_mixup_alphas(
        random_state=np.random.RandomState(7),
        distribution="log_uniform",
        alpha_min=0.8,
        alpha_max=0.999,
        size=8,
    )
    unit_samples = np.random.RandomState(7).uniform(0.0, 1.0, size=8)
    expected_partner = 0.001 * (0.2 / 0.001) ** unit_samples
    expected = 1.0 - expected_partner

    np.testing.assert_allclose(actual, expected.astype(np.float32))


def test_log_uniform_mixup_rejects_alpha_max_one():
    with pytest.raises(AssertionError, match="alpha_max < 1"):
        MixupB(
            keys=["image"],
            alpha_key="alpha",
            partner_index_key="partner_index",
            enabled=True,
            distribution="log_uniform",
            alpha_min=0.8,
            alpha_max=1.0,
        )


def test_train_collate_assigns_same_source_derangement_partners(
    tmp_path,
    monkeypatch,
):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.mixup.enabled = True
    cfg.train.mixup.alpha_min = 0.25
    cfg.train.mixup.alpha_max = 0.25
    cfg.data.data_pipeline.train_aug.masking.prob = 0.0
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)
    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
    )
    source_batch = [
        {
            "c1": make_metatensor((1, 32, 32, 32)),
            "c2": make_metatensor((1, 32, 32, 32)),
            "id": source_id,
            "requested_spacing": (2.0, 2.0, 2.0),
        }
        for source_id in range(2)
    ]

    batch = ds.get_collate_fn()(source_batch)
    partner_indices = batch["mixup_partner_index"]
    batch_indices = torch.arange(len(partner_indices))

    assert torch.all(partner_indices != batch_indices)
    assert torch.equal(batch["id"], batch["id"][partner_indices])
    assert "mixup_partner" not in batch



def test_train_collate_applies_masking_after_per_sample_transforms(
    tmp_path,
    monkeypatch,
):
    cfg = _minimal_cfg(scipy_lazy=False)
    masking_cfg = cfg.data.data_pipeline.train_aug.masking
    masking_cfg.prob = 1.0
    masking_cfg.scenario_probabilities.same_both = 1.0
    masking_cfg.scenario_probabilities.one = 0.0
    masking_cfg.scenario_probabilities.different_both = 0.0
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)
    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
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



def _fixed_deformation_transform(lazy=False):
    return RandOneSidedPairDeformationd(
        keys=["c1", "c2"],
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



def test_train_non_spatial_aug_sampling_mode(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    independent_ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
    )
    independent_noise_keys = [
        tuple(transform.keys)
        for transform in next(
            transform.transforms
            for transform in independent_ds.batch_transform.transforms
            if isinstance(transform, ApplySampleTransformsB)
        )
        if isinstance(transform, mT.RandGaussianNoised)
    ]

    cfg.data.data_pipeline.train_aug.non_spatial_sampling = "shared"
    shared_ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
    )
    shared_noise_keys = [
        tuple(transform.keys)
        for transform in next(
            transform.transforms
            for transform in shared_ds.batch_transform.transforms
            if isinstance(transform, ApplySampleTransformsB)
        )
        if isinstance(transform, mT.RandGaussianNoised)
    ]

    assert independent_noise_keys == [("c1",), ("c2",)]
    assert shared_noise_keys == [("c1", "c2")]


def test_train_ds_can_use_adjacent_patch_sampler(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.data.data_pipeline.patching.strategy = "adjacent"
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
    )

    microbatch = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, MicroBatchPatchesB)
    )
    assert isinstance(microbatch.patch_transform, AdjacentPatchesB)


@pytest.mark.parametrize("scipy_lazy", [False, True])
def test_val_ds_backend_and_compose_lazy_policy(
    tmp_path, monkeypatch, scipy_lazy
):
    cfg = _minimal_cfg(scipy_lazy=scipy_lazy)
    metadata_path = _write_dummy_metadata(tmp_path)
    calls = _stub_base_ds(monkeypatch)

    ds = get_val_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="val",
    )

    assert isinstance(ds, BatchTransformDataset)
    assert ds.scipy_lazy is scipy_lazy
    assert ds.resolve_io == "slab"
    assert ds.batch_transform.lazy is None
    sample_transforms = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, ApplySampleTransformsB)
    )
    assert isinstance(sample_transforms.transforms[-1], mT.EnsureTyped)
    assert ds.post_transform is None
    assert calls["train"] == [False]


def test_val_ds_samples_adjacent_patches(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.val_micro_batch_size = 8
    cfg.train.val_patches_per_volume = 4
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_val_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="val",
    )

    microbatch = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, MicroBatchPatchesB)
    )
    spacing_transforms = [
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, RequestedSpacingB)
    ]

    assert microbatch.target_micro_batch_size == 8
    assert isinstance(microbatch.patch_transform, AdjacentPatchesB)
    assert microbatch.patch_transform.count == 4
    sample_transforms = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, ApplySampleTransformsB)
    )
    assert isinstance(sample_transforms.transforms[0], mT.ResizeWithPadOrCropd)

    assert len(spacing_transforms) == 1
    assert spacing_transforms[0].padding_mode == "zeros"


def test_train_ds_applies_sampler_requested_spacing(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.data.data_pipeline.spacing.train.mode = "cont"
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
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
    cfg.data.data_pipeline.spacing.train.mode = "original"
    _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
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


def test_val_ds_uses_sampler_requested_spacing(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_val_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="val",
    )

    assert isinstance(ds, SpacingBatchTransformDataset)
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
        for _ in range(2)
    ]

    transformed = spacing(batch)

    assert all(
        torch.equal(sample["spacing"], torch.tensor([1.75, 1.75, 1.75]))
        for sample in transformed
    )


def test_round_robin_sampler_cycles_spacings_per_batch():
    sampler = SpacingAwareBatchSampler(
        variant_geometries=[
            [
                {
                    "spatial_size": [64, 64, 64],
                    "affine": np.eye(4).tolist(),
                }
            ]
            for _ in range(16)
        ],
        variant_schedule="fixed",
        spacing_mode="disc",
        discrete_spacings=[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
        patch_size=[16, 16, 16],
        patch_count=8,
        target_patch_count=16,
        generator=torch.Generator().manual_seed(0),
        spacing_schedule="round_robin",
    )

    batches = list(sampler)

    assert len(batches) == 8
    assert [batch[0].spacing for batch in batches] == [
        (1.0, 1.0, 1.0),
        (2.0, 2.0, 2.0),
        (1.0, 1.0, 1.0),
        (2.0, 2.0, 2.0),
        (1.0, 1.0, 1.0),
        (2.0, 2.0, 2.0),
        (1.0, 1.0, 1.0),
        (2.0, 2.0, 2.0),
    ]
    assert [request.index for request in batches[0]] == [0, 1]
    assert [request.index for request in batches[-1]] == [14, 15]
    assert all(
        request.spacing == batches[batch_idx][0].spacing
        for batch_idx, batch in enumerate(batches)
        for request in batch
    )


def test_microbatch_sizes_follow_train_cfg(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.train.micro_batch_size = 8
    cfg.train.val_micro_batch_size = 16
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    train_ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
    )
    val_ds = get_val_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="val",
    )

    train_microbatch = next(
        transform
        for transform in train_ds.batch_transform.transforms
        if isinstance(transform, MicroBatchPatchesB)
    )
    val_microbatch = next(
        transform
        for transform in val_ds.batch_transform.transforms
        if isinstance(transform, MicroBatchPatchesB)
    )
    assert train_microbatch.target_micro_batch_size == 8
    assert val_microbatch.target_micro_batch_size == 16
    assert isinstance(val_microbatch.patch_transform, AdjacentPatchesB)
    assert val_microbatch.patch_transform.count == cfg.train.val_patches_per_volume


def test_train_ds_requires_two_source_volumes_per_patch_group(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.data.data_pipeline.patching.count = cfg.train.micro_batch_size
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    with pytest.raises(AssertionError, match="at least two source volumes"):
        get_train_ds(
            cfg=_training_cfg(cfg),
            data_cfg=cfg.data,
            seed=cfg.seed,
            split="train",
        )


def test_train_ds_wires_single_microbatch(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
    )

    microbatch_transform = next(
        transform
        for transform in ds.batch_transform.transforms
        if isinstance(transform, MicroBatchPatchesB)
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

    assert microbatch_transform.target_micro_batch_size == 4
    assert len(transformed) == 4
    assert {sample["source_volume_count"] for sample in transformed} == {4}


def test_train_ds_patch_group_requires_two_source_volumes(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    cfg.data.data_pipeline.patching.count = 4
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    with pytest.raises(AssertionError, match="at least two source volumes"):
        get_train_ds(
            cfg=_training_cfg(cfg),
            data_cfg=cfg.data,
            seed=cfg.seed,
            split="train",
        )


def test_train_and_val_ds_use_all_against_all_negatives(tmp_path, monkeypatch):
    cfg = _minimal_cfg(scipy_lazy=False)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    train_ds = get_train_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="train",
    )
    val_ds = get_val_ds(
        cfg=_training_cfg(cfg),
        data_cfg=cfg.data,
        seed=cfg.seed,
        split="val",
    )

    assert all(
        transform.key != "neg_indices"
        for ds in (train_ds, val_ds)
        for transform in ds.batch_transform.transforms
        if hasattr(transform, "key")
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

    patching = RandomNonOverlappingPatchesB(
        keys=["c1", "c2"],
        patch_size=[8, 8, 8],
        count=2,
        lazy=True,
    )
    batch_transforms = [
        RequestedSpacingB(
            keys=["c1", "c2"],
            request_key="requested_spacing",
            spacing_key="spacing",
            padding_mode="zeros",
        ),
        MicroBatchPatchesB(
            patch_transform=patching,
            target_micro_batch_size=4,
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
    variant_geometries = [
        [
            {
                "spatial_size": [size, size, size],
                "affine": np.eye(4).tolist(),
            }
        ]
        for size in [64] * 10 + [32] * 10
    ]
    return SpacingAwareBatchSampler(
        variant_geometries=variant_geometries,
        variant_schedule="random",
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
        variant_geometries=[[geometry] for _ in range(4)],
        variant_schedule="fixed",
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
                sampler.variant_geometries[request.index][request.variant_index],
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


def test_spacing_sampler_uses_the_selected_variant_geometry():
    small_geometry = {
        "spatial_size": [8, 8, 8],
        "affine": np.eye(4).tolist(),
    }
    large_geometry = {
        "spatial_size": [16, 16, 16],
        "affine": np.eye(4).tolist(),
    }
    sampler = SpacingAwareBatchSampler(
        variant_geometries=[
            [small_geometry, large_geometry]
            for _ in range(4)
        ],
        variant_schedule="fixed",
        spacing_mode="disc",
        discrete_spacings=[[1.0, 1.0, 1.0]],
        patch_size=[8, 8, 8],
        patch_count=3,
        target_patch_count=4,
        generator=torch.Generator().manual_seed(0),
        spacing_schedule="round_robin",
    )
    sampler.fixed_variant_indices = [0, 1, 0, 1]

    batches = list(sampler)

    assert [[request.variant_index for request in batch] for batch in batches] == [
        [0, 1],
        [0, 1],
    ]
    for batch in batches:
        capacities = [
            patch_capacity(
                sampler.variant_geometries[request.index][request.variant_index],
                request.spacing,
                sampler.patch_size,
                sampler.patch_count,
            )
            for request in batch
        ]
        assert capacities == [1, 3]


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
                        variant_index=0,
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


def test_spacing_sampler_draws_one_uniform_isotropic_spacing_per_source_pair():
    sampler = SpacingAwareBatchSampler(
        variant_geometries=[
            [
                {
                    "spatial_size": [160, 160, 160],
                    "affine": np.eye(4).tolist(),
                }
            ]
            for _ in range(40)
        ],
        variant_schedule="random",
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
        assert len({request.spacing for request in batch}) == len(batch)
        capacities = []
        for request in batch:
            spacing = request.spacing
            assert spacing[0] == spacing[1] == spacing[2]
            assert 0.75 <= spacing[0] <= 5.0
            sampled_spacings.append(spacing)
            capacities.append(patch_capacity(
                sampler.variant_geometries[request.index][request.variant_index],
                spacing, sampler.patch_size, sampler.patch_count,
            ))
        assert sum(capacities) >= sampler.target_patch_count
        assert sum(capacities[:-1]) < sampler.target_patch_count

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
        MicroBatchPatchesB(
            patch_transform=RandomNonOverlappingPatchesB(
                keys=["c1", "c2"],
                patch_size=[8, 8, 8],
                count=2,
                lazy=True,
            ),
            target_micro_batch_size=4,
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
        variant_geometries=[
            [
                {
                    "spatial_size": [16, 16, 16],
                    "affine": np.eye(4).tolist(),
                }
            ]
            for _ in base
        ],
        variant_schedule="fixed",
        spacing_mode="cont",
        const_spacing=[1.0, 1.0, 1.0],
        discrete_spacings=[[1.0, 1.0, 1.0]],
        continuous_spacing_min=[0.75, 0.75, 0.75],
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
        assert batch["patch_id"].shape == (4,)
        assert batch["spacing"].shape == (4, 3)

    def test_persistent_workers_return_resolved_batches(self):
        loader = _make_batch_transform_loader(num_workers=2, persistent_workers=True)
        batch = next(iter(loader))

        assert batch["c1"].shape == (4, 1, 8, 8, 8)

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_adaptive_batches_return_fixed_microbatches_across_worker_counts(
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
                assert batch["spacing"].unique(dim=0).shape[0] == 2
                assert torch.equal(
                    batch["source_volume_count"], torch.full((4,), 2)
                )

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


def test_sample_patches_flattens_volume_patches():
    batch_list = [
        {"c1": make_metatensor((1, 16, 16, 16)), "volume_id": sample_idx}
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
    assert [sample["volume_id"] for sample in flattened] == [0, 0, 1, 1]


def test_microbatch_consumes_the_planned_source_volumes():
    batch_list = [
        {
            "c1": make_metatensor((1, size, size, size)),
            "volume_id": volume_id,
        }
        for volume_id, size in enumerate([16, 8, 8])
    ]
    transform = MicroBatchPatchesB(
        patch_transform=RandomNonOverlappingPatchesB(
            keys=["c1"],
            patch_size=[8, 8, 8],
            count=4,
            lazy=True,
        ),
        target_micro_batch_size=6,
    )
    transform.set_random_state(seed=0)

    flattened = transform(batch_list)

    assert len(flattened) == 6
    assert [sample["volume_id"] for sample in flattened] == [0, 0, 0, 0, 1, 2]
    assert {sample["source_volume_count"] for sample in flattened} == {3}


def test_patch_group_fails_when_planned_batch_cannot_fill_target():
    batch_list = [
        {
            "c1": make_metatensor((1, 8, 8, 8)),
        }
        for _ in range(3)
    ]
    transform = MicroBatchPatchesB(
        patch_transform=RandomNonOverlappingPatchesB(
            keys=["c1"],
            patch_size=[8, 8, 8],
            count=2,
            lazy=True,
        ),
        target_micro_batch_size=4,
    )

    with pytest.raises(AssertionError, match="produced 3 patches"):
        transform(batch_list)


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


def test_round_robin_sampler_requires_disc_mode_and_two_volumes():
    with pytest.raises(AssertionError, match="cycles through the discrete spacings"):
        SpacingAwareBatchSampler(
            variant_geometries=[
                [
                    {
                        "spatial_size": [64, 64, 64],
                        "affine": np.eye(4).tolist(),
                    }
                ]
            ],
            variant_schedule="fixed",
            spacing_mode="cont",
            continuous_spacing_min=[1.0, 1.0, 1.0],
            continuous_spacing_max=[2.0, 2.0, 2.0],
            patch_size=[16, 16, 16],
            patch_count=8,
            target_patch_count=16,
            spacing_schedule="round_robin",
        )
    with pytest.raises(AssertionError, match="at least two source volumes"):
        SpacingAwareBatchSampler(
            variant_geometries=[
                [
                    {
                        "spatial_size": [64, 64, 64],
                        "affine": np.eye(4).tolist(),
                    }
                ],
                [
                    {
                        "spatial_size": [64, 64, 64],
                        "affine": np.eye(4).tolist(),
                    }
                ],
            ],
            variant_schedule="fixed",
            spacing_mode="disc",
            discrete_spacings=[[1.0, 1.0, 1.0]],
            patch_size=[16, 16, 16],
            patch_count=16,
            target_patch_count=16,
            spacing_schedule="round_robin",
        )


def test_mixed_spacing_resampling_preserves_pairs_and_caps_patches():
    image = make_metatensor((1, 48, 48, 48), rng=np.random.default_rng(0))
    batch = [
        {"c1": image.clone(), "c2": image.clone(), "id": index,
         "requested_spacing": (spacing,) * 3}
        for index, spacing in enumerate([1.0, 2.0])
    ]
    resample = RequestedSpacingB(
        keys=["c1", "c2"], request_key="requested_spacing",
        spacing_key="spacing", padding_mode="zeros",
    )
    batch = resample(batch)
    assert batch[0]["c1"].shape != batch[1]["c1"].shape
    patches = MicroBatchPatchesB(
        patch_transform=RandomNonOverlappingPatchesB(
            keys=["c1", "c2"], patch_size=[4, 4, 4], count=16,
        ), target_micro_batch_size=32,
    )(batch)
    assert len(patches) == 32
    assert [sum(patch["id"] == index for patch in patches) for index in range(2)] == [16, 16]
    for patch in patches:
        torch.testing.assert_close(patch["c1"], patch["c2"])
        torch.testing.assert_close(patch["spacing"], torch.full((3,), float(patch["id"] + 1)))
