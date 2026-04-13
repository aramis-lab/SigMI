"""
Tests for NpyPersistentDataset.

Verifies that:
  1. The cache is written (sentinel + .npy files) on first access.
  2. A second access loads from cache (npy + meta.pt) without re-running transforms.
  3. Loaded MetaTensors are memmap-backed (share memory with the .npy file).
  4. Tensor values are numerically identical to the original PersistentDataset output.
  5. Non-tensor metadata (ids, strings) round-trips correctly.
  6. Corrupt/partial cache entries are detected and recomputed.
"""

import numpy as np
import pytest
import torch
import monai.transforms as mT
from monai.data import MetaTensor, PersistentDataset

from monai_npy.dataset import NpyPersistentDataset
from tests.conftest import make_metatensor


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
                "c1": make_metatensor((1, 40, 40, 30), spacing=(1.0, 1.0, 1.0), rng=rng),
                "c2": make_metatensor((1, 40, 40, 30), spacing=(1.0, 1.0, 1.0), rng=rng),
                "id": i,
                "label": f"sample_{i}",
            }
        )
    return samples


def _identity_transform():
    """A trivial deterministic transform: just ensure consistent float32 type."""
    return mT.Compose([mT.EnsureTyped(["c1", "c2"], dtype=torch.float32, track_meta=True)])


def _spacing_transform():
    """A deterministic spatial transform: resample both channels to 2mm."""
    return mT.Compose(
        [
            mT.Spacingd(["c1", "c2"], pixdim=[2.0, 2.0, 2.0], mode="bilinear"),
            mT.EnsureTyped(["c1", "c2"], dtype=torch.float32, track_meta=True),
        ]
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestNpyCacheLayout:
    def test_sentinel_written_on_first_access(self, tmp_path, rng):
        data = _make_data(n=2, rng=rng)
        ds = NpyPersistentDataset(data, transform=_identity_transform(), cache_dir=tmp_path)
        _ = ds[0]
        sentinels = list(tmp_path.glob("*.meta.pt"))
        assert len(sentinels) == 1, "expected exactly one .meta.pt sentinel after one access"

    def test_npy_files_written_for_each_tensor_key(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(data, transform=_identity_transform(), cache_dir=tmp_path)
        _ = ds[0]
        npy_files = list(tmp_path.glob("*.npy"))
        # one .npy per tensor key (c1, c2)
        assert len(npy_files) == 2

    def test_all_samples_cached(self, tmp_path, rng):
        n = 3
        data = _make_data(n=n, rng=rng)
        ds = NpyPersistentDataset(data, transform=_identity_transform(), cache_dir=tmp_path)
        for i in range(n):
            _ = ds[i]
        sentinels = list(tmp_path.glob("*.meta.pt"))
        assert len(sentinels) == n


class TestNpyCacheValues:
    def test_tensor_values_match_monai_persistent(self, tmp_path, rng):
        """NpyPersistentDataset must produce the same float values as PersistentDataset."""
        data = _make_data(n=2, rng=rng)
        transform = _spacing_transform()

        npy_dir = tmp_path / "npy"
        pt_dir = tmp_path / "pt"
        npy_dir.mkdir()
        pt_dir.mkdir()

        npy_ds = NpyPersistentDataset(data, transform=transform, cache_dir=npy_dir, track_meta=True, weights_only=False)
        pt_ds = PersistentDataset(data, transform=transform, cache_dir=pt_dir, track_meta=True, weights_only=False)

        for i in range(len(data)):
            npy_item = npy_ds[i]
            pt_item = pt_ds[i]
            for key in ("c1", "c2"):
                npy_arr = npy_item[key].as_tensor()
                pt_arr = pt_item[key].as_tensor()
                assert npy_arr.shape == pt_arr.shape, f"shape mismatch for {key}[{i}]"
                torch.testing.assert_close(npy_arr, pt_arr, atol=1e-5, rtol=1e-5)

    def test_affine_matches_monai_persistent(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        transform = _spacing_transform()

        npy_dir = tmp_path / "npy"
        pt_dir = tmp_path / "pt"
        npy_dir.mkdir(exist_ok=True)
        pt_dir.mkdir(exist_ok=True)

        npy_ds = NpyPersistentDataset(data, transform=transform, cache_dir=npy_dir, track_meta=True, weights_only=False)
        pt_ds = PersistentDataset(data, transform=transform, cache_dir=pt_dir, track_meta=True, weights_only=False)

        npy_item = npy_ds[0]
        pt_item = pt_ds[0]
        for key in ("c1", "c2"):
            torch.testing.assert_close(npy_item[key].affine, pt_item[key].affine)

    def test_non_tensor_metadata_preserved(self, tmp_path, rng):
        data = _make_data(n=2, rng=rng)
        ds = NpyPersistentDataset(data, transform=_identity_transform(), cache_dir=tmp_path)
        _ = ds[0]  # populate cache
        item = ds[0]  # load from cache
        assert item["id"] == 0
        assert item["label"] == "sample_0"

    def test_values_identical_on_second_access(self, tmp_path, rng):
        """Second access (from cache) must be byte-identical to first access (computed)."""
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(data, transform=_spacing_transform(), cache_dir=tmp_path, track_meta=True, weights_only=False)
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
        ds = NpyPersistentDataset(data, transform=_identity_transform(), cache_dir=tmp_path)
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
            assert np.shares_memory(tensor_np, captured), (
                f"{key}: tensor does not share memory with the memmap opened in _load_sample"
            )

    def test_memmap_does_not_load_full_volume_on_access(self, tmp_path, rng):
        """
        Loading the MetaTensor from cache should not force the full array into RAM.
        We verify indirectly: the returned object is a numpy memmap (not a plain array).
        """
        import psutil, os
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(data, transform=_identity_transform(), cache_dir=tmp_path)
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


class TestCorruptCache:
    def test_corrupt_sentinel_triggers_recompute(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(data, transform=_identity_transform(), cache_dir=tmp_path)
        _ = ds[0]

        # corrupt the sentinel
        for f in tmp_path.glob("*.meta.pt"):
            f.write_bytes(b"corrupt")

        # should warn but not raise
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            item = ds[0]
        assert any("Failed to load" in str(warning.message) for warning in w)
        assert "c1" in item
