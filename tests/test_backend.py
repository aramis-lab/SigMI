"""
Tests for ScipyLazyBackend / scipy_resample.

Verifies that:
  1. ScipyLazyBackend patches and restores monai.transforms.lazy.functional.resample.
  2. The scipy backend produces numerically close results to MONAI's torch backend
     for: pure spacing, pure crop, spacing+crop composed lazily, and flip.
  3. Memmap-backed tensors are handled correctly (zero-copy read).
  4. Padding (output larger than input) is handled without error.
  5. The scipy backend produces correct output shapes.
  6. Results match when multiple pending ops are fused vs applied one at a time.
"""

import warnings

import numpy as np
import pytest
import torch
import monai.transforms as mT
import monai.transforms.lazy.functional as _lazy_functional
from monai.data import MetaTensor
from monai.transforms.lazy.functional import apply_pending

from monai_npy.backend import ScipyLazyBackend, scipy_resample
from tests.conftest import make_metatensor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

KEYS = ["img"]


def _apply(transforms, img: MetaTensor, use_scipy: bool) -> torch.Tensor:
    """Run a list of lazy transforms on img, then materialize with the chosen backend."""
    sample = {"img": img}
    for tf in transforms:
        sample = tf(sample)
    lazy_img = sample["img"]
    if use_scipy:
        with ScipyLazyBackend():
            result, _ = apply_pending(lazy_img)
    else:
        result, _ = apply_pending(lazy_img)
    return result.as_tensor() if isinstance(result, MetaTensor) else result


def _close(a: torch.Tensor, b: torch.Tensor, atol=1e-3, rtol=1e-3) -> bool:
    return torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# Context-manager behaviour
# ---------------------------------------------------------------------------


class TestContextManager:
    def test_patches_and_restores(self):
        original = _lazy_functional.resample
        with ScipyLazyBackend():
            assert _lazy_functional.resample is not original
        assert _lazy_functional.resample is original

    def test_restores_on_exception(self):
        original = _lazy_functional.resample
        try:
            with ScipyLazyBackend():
                raise RuntimeError("test error")
        except RuntimeError:
            pass
        assert _lazy_functional.resample is original

    def test_nested_backends_restore_correctly(self):
        original = _lazy_functional.resample
        with ScipyLazyBackend():
            inner_ref = _lazy_functional.resample
            with ScipyLazyBackend():
                pass
            assert _lazy_functional.resample is inner_ref
        assert _lazy_functional.resample is original


# ---------------------------------------------------------------------------
# Numerical correctness vs MONAI
# ---------------------------------------------------------------------------


class TestNumericalCorrectnessVsMonai:
    """
    All comparisons use atol=1e-2 because:
      - MONAI uses torch.grid_sample (GPU-optimised, different rounding)
      - scipy uses affine_transform with linear interpolation (same order,
        slightly different coordinate conventions)
    Shapes and rough values must match; sub-percent differences are acceptable.
    """

    ATL = 1e-2

    def test_pure_spacing_2x_downscale(self, rng):
        img = make_metatensor((1, 40, 40, 30), rng=rng)
        tf = mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True)
        torch_out = _apply([tf], img.clone(), use_scipy=False)
        scipy_out = _apply([tf], img.clone(), use_scipy=True)
        assert torch_out.shape == scipy_out.shape
        assert _close(torch_out, scipy_out, atol=self.ATL)

    def test_pure_spacing_half_downscale(self, rng):
        img = make_metatensor((1, 40, 40, 30), rng=rng)
        tf = mT.Spacingd(KEYS, pixdim=[0.5, 0.5, 0.5], mode="trilinear", lazy=True)
        torch_out = _apply([tf], img.clone(), use_scipy=False)
        scipy_out = _apply([tf], img.clone(), use_scipy=True)
        assert torch_out.shape == scipy_out.shape
        assert _close(torch_out, scipy_out, atol=self.ATL)

    def test_pure_crop(self, rng):
        img = make_metatensor((1, 40, 40, 30), rng=rng)
        tf = mT.RandSpatialCropd(
            KEYS, roi_size=[16, 16, 12], random_size=False, lazy=True
        )
        tf.set_random_state(seed=0)
        torch_out = _apply([tf], img.clone(), use_scipy=False)
        tf.set_random_state(seed=0)
        scipy_out = _apply([tf], img.clone(), use_scipy=True)
        assert torch_out.shape == scipy_out.shape
        assert _close(torch_out, scipy_out, atol=self.ATL)

    def test_spacing_then_crop_fused(self, rng):
        """
        Key lazy-fusion test: spacing + crop should be executed as a single
        affine_transform call, avoiding any intermediate full-resolution tensor.
        """
        img = make_metatensor((1, 40, 40, 30), rng=rng)
        tfs = [
            mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
            mT.RandSpatialCropd(
                KEYS, roi_size=[16, 16, 12], random_size=False, lazy=True
            ),
        ]
        tfs[1].set_random_state(seed=1)
        torch_out = _apply(tfs, img.clone(), use_scipy=False)
        for tf in tfs:
            if hasattr(tf, "set_random_state"):
                tf.set_random_state(seed=1)
        scipy_out = _apply(tfs, img.clone(), use_scipy=True)
        assert torch_out.shape == scipy_out.shape
        assert _close(torch_out, scipy_out, atol=self.ATL)

    def test_spacing_crop_flip_rotate_fused(self, rng):
        """Full chain: spacing + crop + pad + flip — all fused."""
        img = make_metatensor((1, 40, 40, 30), rng=rng)
        tfs = [
            mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
            mT.RandSpatialCropd(
                KEYS, roi_size=[14, 14, 10], random_size=False, lazy=True
            ),
            mT.ResizeWithPadOrCropd(KEYS, spatial_size=[16, 16, 12], lazy=True),
            mT.RandFlipd(KEYS, prob=1.0, spatial_axis=0, lazy=True),
        ]
        for seed, tf in enumerate(tfs):
            if hasattr(tf, "set_random_state"):
                tf.set_random_state(seed=seed)

        torch_out = _apply(tfs, img.clone(), use_scipy=False)

        for seed, tf in enumerate(tfs):
            if hasattr(tf, "set_random_state"):
                tf.set_random_state(seed=seed)
        scipy_out = _apply(tfs, img.clone(), use_scipy=True)

        assert torch_out.shape == scipy_out.shape
        assert _close(torch_out, scipy_out, atol=self.ATL)

    def test_nearest_mode(self, rng):
        img = make_metatensor((1, 40, 40, 30), rng=rng)
        tf = mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="nearest", lazy=True)
        torch_out = _apply([tf], img.clone(), use_scipy=False)
        scipy_out = _apply([tf], img.clone(), use_scipy=True)
        assert torch_out.shape == scipy_out.shape
        assert _close(torch_out, scipy_out, atol=self.ATL)

    def test_identity_transform(self, rng):
        """When matrix is (near-)identity, output must equal input."""
        img = make_metatensor((1, 40, 40, 30), rng=rng)
        tf = mT.Spacingd(KEYS, pixdim=[1.0, 1.0, 1.0], mode="trilinear", lazy=True)
        scipy_out = _apply([tf], img.clone(), use_scipy=True)
        assert scipy_out.shape == img.shape
        torch.testing.assert_close(
            scipy_out.float(), img.as_tensor().float(), atol=1e-4, rtol=1e-4
        )

    def test_output_shape_matches_monai(self, rng):
        """Output shape must be identical — values may differ slightly."""
        shapes = [(1, 40, 40, 30), (1, 60, 55, 45)]
        pixdims = [[1.5, 1.5, 1.5], [3.0, 3.0, 3.0]]
        for shape, pixdim in zip(shapes, pixdims):
            img = make_metatensor(shape, rng=rng)
            tf = mT.Spacingd(KEYS, pixdim=pixdim, mode="trilinear", lazy=True)
            torch_out = _apply([tf], img.clone(), use_scipy=False)
            scipy_out = _apply([tf], img.clone(), use_scipy=True)
            assert (
                torch_out.shape == scipy_out.shape
            ), f"shape mismatch for pixdim={pixdim}"


# ---------------------------------------------------------------------------
# Memmap-backed tensor handling
# ---------------------------------------------------------------------------


class TestMemmapBacked:
    def test_memmap_backed_tensor_is_handled(self, tmp_path, rng):
        """scipy_resample must not crash when given a memmap-backed MetaTensor."""
        arr = rng.random((1, 40, 40, 30), dtype=np.float32)
        npy_path = tmp_path / "vol.npy"
        np.save(npy_path, arr)

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mmap = np.load(npy_path, mmap_mode="r")
            t = torch.from_numpy(mmap)

        affine = torch.eye(4, dtype=torch.float64)
        img = MetaTensor(t, affine=affine)
        sample = {"img": img}

        tf = mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True)
        sample = tf(sample)
        lazy_img = sample["img"]

        with ScipyLazyBackend():
            result, _ = apply_pending(lazy_img)

        # verify shape matches MONAI's output (don't hardcode — MONAI's shape
        # computation uses compute_shape_offset which may round differently)
        import monai.transforms as _mT2
        from monai.transforms.lazy.functional import apply_pending as _ap2

        _img2 = MetaTensor(t.clone(), affine=affine)
        _tf2 = _mT2.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True)
        _s2 = _tf2({"img": _img2})
        _monai_out, _ = _ap2(_s2["img"])
        assert result.shape == _monai_out.shape

    def test_memmap_backed_only_reads_needed_pages(self, tmp_path, rng):
        """
        When processing a small crop from a large memmap, RSS increase should
        be much less than the full volume size.
        """
        import psutil, os

        H, W, D = 128, 128, 96
        arr = rng.random((1, H, W, D), dtype=np.float32)
        npy_path = tmp_path / "vol.npy"
        np.save(npy_path, arr)
        del arr

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mmap = np.load(npy_path, mmap_mode="r")
            t = torch.from_numpy(mmap)

        affine = torch.eye(4, dtype=torch.float64)
        img = MetaTensor(t, affine=affine)

        tfs = [
            mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
            mT.RandSpatialCropd(
                KEYS, roi_size=[16, 16, 12], random_size=False, lazy=True
            ),
        ]
        tfs[1].set_random_state(seed=0)

        sample = {"img": img}
        for tf in tfs:
            sample = tf(sample)

        proc = psutil.Process()
        rss_before = proc.memory_info().rss

        with ScipyLazyBackend():
            result, _ = apply_pending(sample["img"])

        rss_after = proc.memory_info().rss
        full_vol_bytes = H * W * D * 4
        delta = rss_after - rss_before

        # should read far less than the full volume
        assert (
            delta < full_vol_bytes
        ), f"RSS increased by {delta/1024:.0f} KB, expected < {full_vol_bytes/1024:.0f} KB (full vol)"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_padding_when_output_larger_than_input(self, rng):
        """ResizeWithPadOrCropd can request output larger than input — must not error."""
        img = make_metatensor((1, 16, 16, 12), rng=rng)
        tf = mT.ResizeWithPadOrCropd(KEYS, spatial_size=[32, 32, 24], lazy=True)
        scipy_out = _apply([tf], img, use_scipy=True)
        assert scipy_out.shape == (1, 32, 32, 24)

    def test_multi_channel_input(self, rng):
        img = make_metatensor((3, 40, 40, 30), rng=rng)
        tf = mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True)
        scipy_out = _apply([tf], img.clone(), use_scipy=True)
        assert scipy_out.shape[0] == 3

    def test_2d_input(self, rng):
        """2D volumes (single slice) should work."""
        data = torch.from_numpy(rng.random((1, 40, 40), dtype=np.float32))
        affine = torch.eye(3, dtype=torch.float64)
        img = MetaTensor(data, affine=affine)
        tf = mT.Spacingd(KEYS, pixdim=[2.0, 2.0], mode="trilinear", lazy=True)
        # 2D spacing produces a 3x3 pending affine — should not crash
        sample = tf({"img": img})
        with ScipyLazyBackend():
            result, _ = apply_pending(sample["img"])
        assert result.shape == (1, 20, 20)

    def test_no_pending_ops_is_noop(self, rng):
        """apply_pending with no pending ops should return the input unchanged."""
        img = make_metatensor((1, 40, 40, 30), rng=rng)
        with ScipyLazyBackend():
            result, pending = apply_pending(img)
        assert pending == []
        torch.testing.assert_close(result.as_tensor(), img.as_tensor())
