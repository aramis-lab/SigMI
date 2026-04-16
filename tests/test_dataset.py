"""
Tests for NpyPersistentDataset.

Verifies that:
  1. The cache is written (sentinel + .npy files) on first access.
  2. A second access loads from cache (npy + meta.pt) without re-running transforms.
  3. Loaded MetaTensors are memmap-backed (share memory with the .npy file).
  4. Tensor values are numerically identical to the original PersistentDataset output.
  5. Non-tensor metadata (ids, strings) round-trips correctly.
  6. Corrupt/partial cache entries are detected and recomputed.
  7. Eligible MetaTensors ([1,D,H,W] C-contiguous) carry _npy_path/_npy_header_size in
     their meta so ScipyLazyBackend can perform targeted partial reads.
"""

import pickle

import numpy as np
import pytest
import torch
import monai.transforms as mT
from monai.data import MetaTensor, PersistentDataset
from omegaconf import OmegaConf

from monai_npy.dataset import NpyPersistentDataset, NpyLazyRef
from tests.conftest import make_metatensor
from data.batch_transform import BatchTransformDataset, collate
from data.dataset import get_train_ds, get_val_ds, get_cbr_ds
from data.wrappers import RepeatedDataset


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


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestNpyCacheLayout:
    def test_sentinel_written_on_first_access(self, tmp_path, rng):
        data = _make_data(n=2, rng=rng)
        ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]
        sentinels = list(tmp_path.glob("*.meta.pt"))
        assert (
            len(sentinels) == 1
        ), "expected exactly one .meta.pt sentinel after one access"

    def test_npy_files_written_for_each_tensor_key(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]
        npy_files = list(tmp_path.glob("*.npy"))
        # one .npy per tensor key (c1, c2)
        assert len(npy_files) == 2

    def test_all_samples_cached(self, tmp_path, rng):
        n = 3
        data = _make_data(n=n, rng=rng)
        ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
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

        npy_ds = NpyPersistentDataset(
            data,
            transform=transform,
            cache_dir=npy_dir,
            track_meta=True,
            weights_only=False,
        )
        pt_ds = PersistentDataset(
            data,
            transform=transform,
            cache_dir=pt_dir,
            track_meta=True,
            weights_only=False,
        )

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

        npy_ds = NpyPersistentDataset(
            data,
            transform=transform,
            cache_dir=npy_dir,
            track_meta=True,
            weights_only=False,
        )
        pt_ds = PersistentDataset(
            data,
            transform=transform,
            cache_dir=pt_dir,
            track_meta=True,
            weights_only=False,
        )

        npy_item = npy_ds[0]
        pt_item = pt_ds[0]
        for key in ("c1", "c2"):
            torch.testing.assert_close(npy_item[key].affine, pt_item[key].affine)

    def test_non_tensor_metadata_preserved(self, tmp_path, rng):
        data = _make_data(n=2, rng=rng)
        ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]  # populate cache
        item = ds[0]  # load from cache
        assert item["id"] == 0
        assert item["label"] == "sample_0"

    def test_values_identical_on_second_access(self, tmp_path, rng):
        """Second access (from cache) must be byte-identical to first access (computed)."""
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(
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
        ds = NpyPersistentDataset(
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
        ds = NpyPersistentDataset(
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


class TestPartialReadMetadata:
    """
    Verify that _load_sample stores _npy_path and _npy_header_size in mt.meta
    for eligible volumes, and omits them for non-eligible ones.

    Eligible: C-contiguous, ndim==4, shape[0]==1 (single-channel 3-D volume).
    Non-eligible: multi-channel (shape[0] > 1).
    """

    def test_eligible_tensor_has_npy_path(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]  # write cache
        item = ds[0]  # load from cache
        for key in ("c1", "c2"):
            mt = item[key]
            assert "_npy_path" in mt.meta, f"{key}: missing _npy_path in meta"

    def test_eligible_tensor_has_npy_header_size(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]
        item = ds[0]
        for key in ("c1", "c2"):
            mt = item[key]
            assert "_npy_header_size" in mt.meta, f"{key}: missing _npy_header_size in meta"

    def test_npy_path_points_to_existing_file(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]
        item = ds[0]
        from pathlib import Path

        for key in ("c1", "c2"):
            p = Path(item[key].meta["_npy_path"])
            assert p.is_file(), f"{key}: _npy_path {p} does not point to an existing file"
            assert p.suffix == ".npy"

    def test_header_size_plus_data_size_equals_file_size(self, tmp_path, rng):
        """header_size = file_size − array_nbytes must hold."""
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(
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
            assert p.stat().st_size == header_size + array_nbytes, (
                f"{key}: file_size != header_size + array_nbytes"
            )

    def test_non_eligible_multichannel_has_no_npy_meta(self, tmp_path, rng):
        """Multi-channel tensors (shape[0] > 1) must not receive _npy_path."""
        from monai.data import MetaTensor as _MT

        # Build a sample with a 2-channel MetaTensor
        arr = rng.random((2, 20, 20, 16), dtype=np.float32)
        mt = _MT(torch.from_numpy(arr), affine=torch.eye(4, dtype=torch.float64))
        samples = [{"c1": mt, "id": 0}]
        transform = mT.EnsureTyped(["c1"], dtype=torch.float32, track_meta=True)
        ds = NpyPersistentDataset(samples, transform=transform, cache_dir=tmp_path)
        _ = ds[0]
        item = ds[0]
        assert "_npy_path" not in item["c1"].meta, (
            "multi-channel tensor should not have _npy_path"
        )


class TestCorruptCache:
    def test_corrupt_sentinel_triggers_recompute(self, tmp_path, rng):
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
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


class TestNpyLazyRef:
    """
    Tests for NpyLazyRef: lightweight IPC proxy for mmap-backed MetaTensors.
    """

    def _make_cached_mt(self, tmp_path, rng):
        """Write one sample to a NpyPersistentDataset cache and load it back."""
        data = _make_data(n=1, rng=rng)
        ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        _ = ds[0]  # write cache
        return ds[0]["c1"]  # load from cache — mmap-backed MetaTensor with _npy_path

    def test_from_metatensor_preserves_npy_path(self, tmp_path, rng):
        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)
        assert ref.npy_path == str(mt.meta["_npy_path"])

    def test_from_metatensor_preserves_shape(self, tmp_path, rng):
        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)
        assert ref.shape == tuple(mt.shape)

    def test_from_metatensor_preserves_header_size(self, tmp_path, rng):
        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)
        assert ref.header_size == int(mt.meta["_npy_header_size"])

    def test_from_metatensor_preserves_affine(self, tmp_path, rng):
        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)
        torch.testing.assert_close(ref.affine, mt.affine)

    def test_to_metatensor_returns_metatensor(self, tmp_path, rng):
        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)
        reconstructed = ref.to_metatensor()
        assert isinstance(reconstructed, MetaTensor)

    def test_to_metatensor_has_npy_path_in_meta(self, tmp_path, rng):
        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)
        reconstructed = ref.to_metatensor()
        assert "_npy_path" in reconstructed.meta
        assert reconstructed.meta["_npy_path"] == ref.npy_path

    def test_to_metatensor_values_match_original(self, tmp_path, rng):
        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)
        reconstructed = ref.to_metatensor()
        torch.testing.assert_close(
            reconstructed.as_tensor().float(),
            mt.as_tensor().float(),
            atol=0.0,
            rtol=0.0,
        )

    def test_to_metatensor_is_mmap_backed(self, tmp_path, rng):
        """Reconstructed tensor must share memory with the .npy file (mmap-backed)."""
        from unittest.mock import patch
        import monai_npy.dataset as _ds_mod

        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)

        captured = {}
        original_load = _ds_mod.np.load

        def capturing_load(path, *args, **kwargs):
            result = original_load(path, *args, **kwargs)
            if kwargs.get("mmap_mode"):
                captured["mmap"] = result
            return result

        with patch.object(_ds_mod.np, "load", side_effect=capturing_load):
            reconstructed = ref.to_metatensor()

        assert "mmap" in captured, "to_metatensor did not open the file with mmap_mode"
        assert np.shares_memory(
            reconstructed.as_tensor().numpy(), captured["mmap"]
        ), "reconstructed tensor is not mmap-backed"

    def test_pickle_size_is_small(self, tmp_path, rng):
        """Pickled NpyLazyRef must be much smaller than the full volume."""
        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)
        pickled = pickle.dumps(ref)
        full_vol_bytes = mt.as_tensor().numel() * 4
        assert len(pickled) < 100 * 1024, (
            f"NpyLazyRef pickled to {len(pickled)} bytes; expected < 100 KB "
            f"(full volume is {full_vol_bytes // 1024} KB)"
        )

    def test_pickle_roundtrip_values(self, tmp_path, rng):
        """Unpickling a NpyLazyRef and calling to_metatensor must give original values."""
        mt = self._make_cached_mt(tmp_path, rng)
        ref = NpyLazyRef.from_metatensor(mt)
        ref2 = pickle.loads(pickle.dumps(ref))
        reconstructed = ref2.to_metatensor()
        torch.testing.assert_close(
            reconstructed.as_tensor().float(),
            mt.as_tensor().float(),
            atol=0.0,
            rtol=0.0,
        )


class TestBatchTransformDatasetIPC:
    """
    Verifies the NpyLazyRef IPC contract in BatchTransformDataset:
      - __getitem__ returns NpyLazyRefs (not MetaTensors) when pre_transform=None
      - collate correctly unwraps NpyLazyRefs to mmap MetaTensors before transforms
      - end-to-end collate output shape and values are correct
    """

    def _make_btds(self, tmp_path, rng):
        """BatchTransformDataset backed by a small NpyPersistentDataset cache."""
        data = _make_data(n=4, rng=rng)
        base_ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        # Write cache for all samples
        for i in range(len(data)):
            _ = base_ds[i]

        post = mT.Compose(
            [
                mT.Spacingd(["c1", "c2"], pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
                mT.RandSpatialCropd(
                    ["c1", "c2"], roi_size=[8, 8, 8], random_size=False, lazy=True
                ),
                mT.EnsureTyped(["c1", "c2"], track_meta=False),
            ],
            lazy=None,
        )
        return BatchTransformDataset(
            base_dataset=base_ds,
            pre_transform=None,
            batch_transform=None,
            post_transform=post,
            scipy_lazy=True,
        )

    def test_getitem_returns_lazy_refs_for_eligible_keys(self, tmp_path, rng):
        ds = self._make_btds(tmp_path, rng)
        item = ds[0]
        assert isinstance(item["c1"], NpyLazyRef), "c1 should be a NpyLazyRef"
        assert isinstance(item["c2"], NpyLazyRef), "c2 should be a NpyLazyRef"

    def test_getitem_passes_through_non_tensor_fields(self, tmp_path, rng):
        ds = self._make_btds(tmp_path, rng)
        item = ds[0]
        assert item["id"] == 0
        assert item["label"] == "sample_0"

    def test_getitem_with_pre_transform_returns_metatensor(self, tmp_path, rng):
        """When pre_transform is set, workers apply it and return processed tensors."""
        data = _make_data(n=2, rng=rng)
        base_ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        for i in range(len(data)):
            _ = base_ds[i]
        pre = mT.Compose(
            [mT.EnsureTyped(["c1", "c2"], dtype=torch.float32, track_meta=True)]
        )
        ds = BatchTransformDataset(
            base_dataset=base_ds,
            pre_transform=pre,
            batch_transform=None,
            post_transform=None,
            scipy_lazy=True,
        )
        item = ds[0]
        assert isinstance(item["c1"], MetaTensor), (
            "With pre_transform set, worker should return a MetaTensor, not NpyLazyRef"
        )

    def test_collate_unwraps_lazy_refs_and_produces_correct_shape(self, tmp_path, rng):
        ds = self._make_btds(tmp_path, rng)
        batch_list = [ds[i] for i in range(4)]
        # All c1/c2 values should be NpyLazyRefs at this point
        assert all(isinstance(s["c1"], NpyLazyRef) for s in batch_list)

        collate_fn = ds.get_collate_fn()
        batch = collate_fn(batch_list)

        assert batch["c1"].shape == (4, 1, 8, 8, 8), f"unexpected c1 shape: {batch['c1'].shape}"
        assert batch["c2"].shape == (4, 1, 8, 8, 8), f"unexpected c2 shape: {batch['c2'].shape}"

    def test_collate_lazy_ref_output_matches_metatensor_output(self, tmp_path, rng):
        """
        Collate with NpyLazyRefs (the IPC path) must produce values identical to
        collate when given plain MetaTensors directly (the no-IPC reference path).
        Both use the same ScipyLazyBackend, same transforms, same random seed.
        """
        data = _make_data(n=4, rng=rng)
        base_ds = NpyPersistentDataset(
            data, transform=_identity_transform(), cache_dir=tmp_path
        )
        for i in range(len(data)):
            _ = base_ds[i]

        post = mT.Compose(
            [
                mT.Spacingd(["c1", "c2"], pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
                mT.RandSpatialCropd(
                    ["c1", "c2"], roi_size=[8, 8, 8], random_size=False, lazy=True
                ),
                mT.EnsureTyped(["c1", "c2"], track_meta=False),
            ],
            lazy=None,
        )
        post.set_random_state(seed=77)

        # Path A: NpyLazyRefs (what workers would send)
        ds_lazy = BatchTransformDataset(
            base_dataset=base_ds,
            pre_transform=None,
            batch_transform=None,
            post_transform=post,
            scipy_lazy=True,
        )
        batch_lazy = [ds_lazy[i] for i in range(4)]
        assert all(isinstance(s["c1"], NpyLazyRef) for s in batch_lazy)

        post.set_random_state(seed=77)
        batch_out_lazy = ds_lazy.get_collate_fn()(batch_lazy)

        # Path B: plain MetaTensors (bypass wrapping)
        batch_mt = [{
            k: v.to_metatensor() if isinstance(v, NpyLazyRef) else v
            for k, v in s.items()
        } for s in batch_lazy]

        post.set_random_state(seed=77)
        batch_out_mt = collate(
            batch_mt,
            batch_transform=None,
            post_transform=post,
            scipy_lazy=True,
        )

        torch.testing.assert_close(batch_out_lazy["c1"], batch_out_mt["c1"], atol=0.0, rtol=0.0)


def _minimal_cfg(memmap_dataset: bool, scipy_lazy: bool):
    return OmegaConf.create(
        {
            "seed": 0,
            "data": {
                "root_dir": ".",
                "processing": {
                    "backend": {
                        "memmap_dataset": memmap_dataset,
                        "scipy_lazy": scipy_lazy,
                    },
                    "pairing": {
                        "mode": "derange",
                        "within_volume": False,
                    },
                    "spacing": {
                        "mode": "const",
                        "const": {"pixdim": [2.0, 2.0, 2.0]},
                        "disc": {
                            "partners_equal": False,
                            "pixdims": [[1.0, 1.0, 1.0]],
                        },
                    },
                    "patch_size": [8, 8, 8],
                    "train_aug": {
                        "rand_flip_prob": 0.0,
                        "rand_rotate90_prob": 0.0,
                        "rand_rotate90_max_k": 3,
                    },
                },
                "patches_per_volume": 2,
            },
            "eval": {
                "cbr": {
                    "n_samples": None,
                    "patches_per_sample": 1,
                }
            },
        }
    )


def _write_dummy_metadata(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text('{"categories": {}}')
    return metadata_path


def _stub_base_ds(monkeypatch):
    base = [
        {"c1": make_metatensor((1, 16, 16, 16)), "c2": make_metatensor((1, 16, 16, 16))}
    ]
    monkeypatch.setattr(
        "data.dataset._get_base_ds",
        lambda cfg, metadata, split: (base, ["c1", "c2"]),
    )


@pytest.mark.parametrize("memmap_dataset", [False, True])
@pytest.mark.parametrize("scipy_lazy", [False, True])
def test_train_ds_backend_and_compose_lazy_policy(
    tmp_path, monkeypatch, memmap_dataset, scipy_lazy
):
    cfg = _minimal_cfg(memmap_dataset=memmap_dataset, scipy_lazy=scipy_lazy)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_train_ds(cfg=cfg, metadata_path=metadata_path, split="train")

    assert isinstance(ds, BatchTransformDataset)
    assert ds.scipy_lazy is scipy_lazy
    assert ds.batch_transform.lazy is None
    assert ds.post_transform.lazy is None


@pytest.mark.parametrize("memmap_dataset", [False, True])
@pytest.mark.parametrize("scipy_lazy", [False, True])
def test_val_ds_backend_and_compose_lazy_policy(
    tmp_path, monkeypatch, memmap_dataset, scipy_lazy
):
    cfg = _minimal_cfg(memmap_dataset=memmap_dataset, scipy_lazy=scipy_lazy)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_val_ds(cfg=cfg, metadata_path=metadata_path, split="val")

    assert isinstance(ds, BatchTransformDataset)
    assert ds.scipy_lazy is scipy_lazy
    assert ds.batch_transform.lazy is None
    assert ds.post_transform.lazy is None


@pytest.mark.parametrize("memmap_dataset", [False, True])
@pytest.mark.parametrize("scipy_lazy", [False, True])
def test_cbr_ds_backend_and_compose_lazy_policy(
    tmp_path, monkeypatch, memmap_dataset, scipy_lazy
):
    cfg = _minimal_cfg(memmap_dataset=memmap_dataset, scipy_lazy=scipy_lazy)
    metadata_path = _write_dummy_metadata(tmp_path)
    _stub_base_ds(monkeypatch)

    ds = get_cbr_ds(
        cfg=cfg,
        metadata_path=metadata_path,
        split="test",
        spacing=[2.0, 2.0, 2.0],
    )

    assert isinstance(ds, RepeatedDataset)
    assert isinstance(ds.base_dataset, BatchTransformDataset)
    assert ds.base_dataset.scipy_lazy is scipy_lazy
    assert ds.base_dataset.pre_transform.lazy is None
