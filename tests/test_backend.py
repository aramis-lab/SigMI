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
  7. _compute_source_bbox returns a correct AABB for the pull affine.
  8. _read_npy_slab reads the correct byte range and returns matching values.
  9. The partial-read path is taken when _npy_path is in mt.meta and matches the
     full mmap path numerically.
"""

import warnings
from copy import deepcopy

import numpy as np
import pytest
import scipy.ndimage
import torch
import monai.transforms as mT
import monai.transforms.lazy.functional as _lazy_functional
from monai.data import MetaTensor

from monai_npy.backend import (
    ScipyLazyBackend,
    scipy_resample,
    _compute_source_bbox,
    _read_npy_slab,
    _read_npy_slab_cached,
)
from monai_npy.dataset import MemmappedPersistentDataset
from monai_npy.nonlinear import (
    BSplineFreeFormDeformationd,
    evaluate_bspline_displacement,
)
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
            result, _ = _lazy_functional.apply_pending(lazy_img)
    else:
        result, _ = _lazy_functional.apply_pending(lazy_img)
    return result.as_tensor() if isinstance(result, MetaTensor) else result


def _close(a: torch.Tensor, b: torch.Tensor, atol=1e-3, rtol=1e-3) -> bool:
    return torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)


def _smooth_control_points(scale: float = 0.75) -> np.ndarray:
    control_points = np.zeros((3, 5, 5, 5), dtype=np.float32)
    control_points[0, 2, 2, 2] = scale
    control_points[1, 1:4, 2, 2] = -scale / 2
    control_points[2, 2, 1:4, 2] = scale / 3
    return control_points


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


class TestNonlinearBSplineLazy:
    ATL = 1e-5

    def test_zero_bspline_matches_monai_identity(self, rng):
        img = make_metatensor((1, 16, 16, 16), rng=rng)
        control_points = np.zeros((3, 5, 5, 5), dtype=np.float32)
        tf = BSplineFreeFormDeformationd(
            KEYS,
            control_points=control_points,
            mode="bilinear",
            padding_mode="border",
            lazy=True,
        )

        out = _apply([tf], img.clone(), use_scipy=True)

        torch.testing.assert_close(
            out.float(),
            img.as_tensor().float(),
            atol=self.ATL,
            rtol=self.ATL,
        )

    def test_zero_bspline_matches_torchio_identity(self, rng):
        import torchio as tio

        img = make_metatensor((1, 12, 12, 12), rng=rng)
        control_points = np.zeros((5, 5, 5, 3), dtype=np.float64)
        subject = tio.Subject(
            img=tio.ScalarImage(
                tensor=img.as_tensor().clone(),
                affine=np.eye(4, dtype=np.float64),
            )
        )
        torchio_out = tio.ElasticDeformation(
            control_points=control_points,
            max_displacement=(0.0, 0.0, 0.0),
            image_interpolation="linear",
        )(subject).img.data

        our_tf = BSplineFreeFormDeformationd(
            KEYS,
            control_points=np.moveaxis(control_points, -1, 0),
            mode="bilinear",
            padding_mode="border",
            lazy=True,
        )
        our_out = _apply([our_tf], img.clone(), use_scipy=True)

        torch.testing.assert_close(
            our_out.float(),
            torchio_out.float(),
            atol=self.ATL,
            rtol=self.ATL,
        )

    def test_bspline_lazy_matches_eager_single_op(self, rng):
        img = make_metatensor((1, 18, 18, 18), rng=rng)
        control_points = _smooth_control_points()
        eager_tf = BSplineFreeFormDeformationd(
            KEYS,
            control_points=control_points,
            mode="bilinear",
            padding_mode="border",
            lazy=False,
        )
        lazy_tf = BSplineFreeFormDeformationd(
            KEYS,
            control_points=control_points,
            mode="bilinear",
            padding_mode="border",
            lazy=True,
        )

        eager = eager_tf({"img": img.clone()})["img"].as_tensor()
        lazy = _apply([lazy_tf], img.clone(), use_scipy=True)

        torch.testing.assert_close(
            lazy.float(),
            eager.float(),
            atol=self.ATL,
            rtol=self.ATL,
        )

    def test_bspline_crop_lazy_matches_eager_bspline_then_lazy_crop(self, rng):
        img = make_metatensor((1, 20, 20, 20), rng=rng)
        control_points = _smooth_control_points()
        eager_bspline = BSplineFreeFormDeformationd(
            KEYS,
            control_points=control_points,
            mode="bilinear",
            padding_mode="border",
            lazy=False,
        )
        crop = mT.CenterSpatialCropd(KEYS, roi_size=[10, 10, 10], lazy=True)

        eager_sample = eager_bspline({"img": img.clone()})
        eager = _apply([crop], eager_sample["img"], use_scipy=True)

        lazy_bspline = BSplineFreeFormDeformationd(
            KEYS,
            control_points=control_points,
            mode="bilinear",
            padding_mode="border",
            lazy=True,
        )
        lazy = _apply([lazy_bspline, crop], img.clone(), use_scipy=True)

        torch.testing.assert_close(
            lazy.float(),
            eager.float(),
            atol=self.ATL,
            rtol=self.ATL,
        )

    def test_affine_bspline_crop_full_and_partial_paths_match(self, tmp_path, rng):
        arr = rng.random((1, 24, 24, 24), dtype=np.float32)
        npy_path = tmp_path / "vol.npy"
        np.save(npy_path, arr)
        header_size = npy_path.stat().st_size - arr.nbytes

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mmap = np.load(npy_path, mmap_mode="r")

        affine = torch.eye(4, dtype=torch.float64)
        mt_partial = MetaTensor(torch.from_numpy(mmap.copy()), affine=affine)
        mt_partial.meta["_npy_path"] = str(npy_path)
        mt_partial.meta["_npy_header_size"] = header_size
        mt_full = MetaTensor(torch.from_numpy(mmap.copy()), affine=affine)

        transforms = [
            mT.Spacingd(KEYS, pixdim=[1.5, 1.5, 1.5], mode="trilinear", lazy=True),
            BSplineFreeFormDeformationd(
                KEYS,
                control_points=_smooth_control_points(scale=0.4),
                mode="bilinear",
                padding_mode="border",
                lazy=True,
            ),
            mT.CenterSpatialCropd(KEYS, roi_size=[8, 8, 8], lazy=True),
            mT.RandFlipd(KEYS, prob=1.0, spatial_axis=0, lazy=True),
        ]

        sample_partial = {"img": mt_partial}
        sample_full = {"img": mt_full}
        for tf in transforms:
            sample_partial = tf(sample_partial)
            sample_full = tf(sample_full)

        with ScipyLazyBackend(resolve_io="slab"):
            out_partial, _ = _lazy_functional.apply_pending(sample_partial["img"])
        with ScipyLazyBackend(resolve_io="mmap"):
            out_full, _ = _lazy_functional.apply_pending(sample_full["img"])

        assert out_partial.shape == out_full.shape
        torch.testing.assert_close(
            out_partial.as_tensor().float(),
            out_full.as_tensor().float(),
            atol=self.ATL,
            rtol=self.ATL,
        )

    def test_multiple_bspline_ops_at_different_chain_locations_full_and_partial_match(
        self, tmp_path, rng
    ):
        arr = rng.random((1, 22, 22, 22), dtype=np.float32)
        npy_path = tmp_path / "multi_ffd.npy"
        np.save(npy_path, arr)
        header_size = npy_path.stat().st_size - arr.nbytes

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mmap = np.load(npy_path, mmap_mode="r")

        affine = torch.eye(4, dtype=torch.float64)
        mt_partial = MetaTensor(torch.from_numpy(mmap.copy()), affine=affine)
        mt_partial.meta["_npy_path"] = str(npy_path)
        mt_partial.meta["_npy_header_size"] = header_size
        mt_full = MetaTensor(torch.from_numpy(mmap.copy()), affine=affine)

        first_bspline = BSplineFreeFormDeformationd(
            KEYS,
            control_points=_smooth_control_points(scale=0.25),
            mode="bilinear",
            padding_mode="border",
            lazy=True,
        )
        crop = mT.CenterSpatialCropd(KEYS, roi_size=[12, 12, 12], lazy=True)
        second_bspline = BSplineFreeFormDeformationd(
            KEYS,
            control_points=_smooth_control_points(scale=-0.15),
            mode="bilinear",
            padding_mode="border",
            lazy=True,
        )
        flip = mT.RandFlipd(KEYS, prob=1.0, spatial_axis=1, lazy=True)
        transforms = [first_bspline, crop, second_bspline, flip]

        partial_sample = {"img": mt_partial}
        full_sample = {"img": mt_full}
        for tf in transforms:
            partial_sample = tf(partial_sample)
            full_sample = tf(full_sample)
        with ScipyLazyBackend(resolve_io="slab"):
            partial, _ = _lazy_functional.apply_pending(partial_sample["img"])
        with ScipyLazyBackend(resolve_io="mmap"):
            full, _ = _lazy_functional.apply_pending(full_sample["img"])

        torch.testing.assert_close(
            partial.as_tensor().float(),
            full.as_tensor().float(),
            atol=self.ATL,
            rtol=self.ATL,
        )


    def test_bspline_displacement_matches_scipy_cubic_coordinates(self):
        control_points = _smooth_control_points(scale=1.0)
        coords = np.stack(
            np.meshgrid(
                np.arange(7, dtype=np.float32),
                np.arange(7, dtype=np.float32),
                np.arange(7, dtype=np.float32),
                indexing="ij",
            ),
            axis=0,
        )
        displacement = evaluate_bspline_displacement(
            control_points=control_points,
            spatial_shape=(7, 7, 7),
            coords=coords,
        )
        expected_axis0 = scipy.ndimage.map_coordinates(
            control_points[0],
            [coords[0] * 4 / 6, coords[1] * 4 / 6, coords[2] * 4 / 6],
            order=3,
            mode="nearest",
            prefilter=True,
        )

        np.testing.assert_allclose(displacement[0], expected_axis0, atol=self.ATL)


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
            result, _ = _lazy_functional.apply_pending(lazy_img)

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
            result, _ = _lazy_functional.apply_pending(sample["img"])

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
            result, _ = _lazy_functional.apply_pending(sample["img"])
        assert result.shape == (1, 20, 20)

    def test_no_pending_ops_is_noop(self, rng):
        """apply_pending with no pending ops should return the input unchanged."""
        img = make_metatensor((1, 40, 40, 30), rng=rng)
        with ScipyLazyBackend():
            result, pending = _lazy_functional.apply_pending(img)
        assert pending == []
        torch.testing.assert_close(result.as_tensor(), img.as_tensor())


# ---------------------------------------------------------------------------
# _compute_source_bbox
# ---------------------------------------------------------------------------


class TestComputeSourceBbox:
    def test_identity_pull_covers_full_output(self):
        """Identity pull affine: every output voxel maps to itself."""
        mat = np.eye(3)
        off = np.zeros(3)
        output_shape = (16, 16, 12)
        source_shape = (32, 32, 24)
        lo, hi = _compute_source_bbox(mat, off, output_shape, source_shape, padding=0)
        # output corners are (0,0,0) and (15,15,11); source corners identical
        np.testing.assert_array_equal(lo, [0, 0, 0])
        np.testing.assert_array_equal(hi, [16, 16, 12])

    def test_2x_downscale_pull_affine(self):
        """
        2x downscale: mat = 2*I, off = 0.
        Output corner (15,15,15) maps to source (30,30,30).
        With padding=2: lo=-2 → clamped 0, hi=33 → clamped to source bounds.
        """
        mat = 2.0 * np.eye(3)
        off = np.zeros(3)
        output_shape = (16, 16, 16)
        source_shape = (32, 32, 32)
        lo, hi = _compute_source_bbox(mat, off, output_shape, source_shape, padding=2)
        np.testing.assert_array_equal(lo, [0, 0, 0])
        np.testing.assert_array_equal(hi, [32, 32, 32])

    def test_small_crop_partial_coverage(self):
        """
        Pure crop with offset: output(8,8,8), source(64,64,64), pull=I, off=(16,16,16).
        Source bbox covers (16,16,16) to (24,24,24) (exclusive) + padding.
        """
        mat = np.eye(3)
        off = np.array([16.0, 16.0, 16.0])
        output_shape = (8, 8, 8)
        source_shape = (64, 64, 64)
        padding = 2
        lo, hi = _compute_source_bbox(mat, off, output_shape, source_shape, padding=padding)
        # source corners: (16,16,16) → (23,23,23)
        # lo = 16 - 2 = 14, hi = 23 + 2 + 1 = 26
        np.testing.assert_array_equal(lo, [14, 14, 14])
        np.testing.assert_array_equal(hi, [26, 26, 26])

    def test_clamped_to_source_bounds(self):
        """
        Lower bound is clamped to 0 when the pull affine maps output corners below origin.

        off = (-5,-5,-5), mat = I, output_shape = (20,20,20), source_shape = (16,16,16).
        Output corner (0,0,0) → source (-5,-5,-5) → lo clamped to 0.
        Output corner (19,19,19) → source (14,14,14) → hi = 14+1 = 15 (exclusive).
        """
        mat = np.eye(3)
        off = np.array([-5.0, -5.0, -5.0])
        output_shape = (20, 20, 20)
        source_shape = (16, 16, 16)
        lo, hi = _compute_source_bbox(mat, off, output_shape, source_shape, padding=0)
        np.testing.assert_array_equal(lo, [0, 0, 0])
        np.testing.assert_array_equal(hi, [15, 15, 15])  # 14 + 1 (exclusive)

    def test_clamped_to_source_upper_bounds(self):
        """Upper bound is clamped to source_shape when pull affine maps output corners beyond it."""
        # off large enough to push hi beyond source bounds
        mat = np.eye(3)
        off = np.array([10.0, 10.0, 10.0])
        output_shape = (20, 20, 20)
        source_shape = (16, 16, 16)
        lo, hi = _compute_source_bbox(mat, off, output_shape, source_shape, padding=0)
        # without clamping: hi = ceil(10+19) + 1 = 30 > 16
        np.testing.assert_array_equal(hi, [16, 16, 16])

    def test_lo_lt_hi_always(self, rng):
        """For random pull affines the bbox must always satisfy lo < hi."""
        for _ in range(20):
            mat = rng.random((3, 3)) * 3.0
            off = (rng.random(3) - 0.5) * 10.0
            output_shape = tuple(int(s) for s in rng.integers(4, 20, size=3))
            source_shape = tuple(int(s) for s in rng.integers(16, 64, size=3))
            lo, hi = _compute_source_bbox(mat, off, output_shape, source_shape, padding=2)
            assert (hi > lo).all(), f"hi={hi} not > lo={lo}"


# ---------------------------------------------------------------------------
# _read_npy_slab
# ---------------------------------------------------------------------------


class TestReadNpySlab:
    def _make_npy(self, tmp_path, rng, shape=(1, 32, 32, 24)):
        arr = rng.random(shape, dtype=np.float32)
        npy_path = tmp_path / "vol.npy"
        np.save(npy_path, arr)
        header_size = npy_path.stat().st_size - arr.nbytes
        return arr, str(npy_path), header_size

    def test_values_match_full_load(self, tmp_path, rng):
        arr, path, hdr = self._make_npy(tmp_path, rng)
        lo = np.array([4, 6, 8])
        hi = np.array([12, 18, 20])
        sub, origin = _read_npy_slab(path, hdr, arr.shape, lo, hi)
        expected = arr[0, 4:12, 6:18, 8:20]
        np.testing.assert_array_equal(sub[0], expected)

    def test_output_shape(self, tmp_path, rng):
        arr, path, hdr = self._make_npy(tmp_path, rng)
        lo = np.array([2, 4, 6])
        hi = np.array([10, 14, 18])
        sub, origin = _read_npy_slab(path, hdr, arr.shape, lo, hi)
        assert sub.shape == (1, 8, 10, 12)

    def test_origin_equals_lo(self, tmp_path, rng):
        arr, path, hdr = self._make_npy(tmp_path, rng)
        lo = np.array([5, 3, 7])
        hi = np.array([15, 13, 17])
        _, origin = _read_npy_slab(path, hdr, arr.shape, lo, hi)
        np.testing.assert_array_equal(origin, [5, 3, 7])

    def test_full_volume_slab(self, tmp_path, rng):
        """Reading the entire volume as a slab must match np.load output."""
        arr, path, hdr = self._make_npy(tmp_path, rng, shape=(1, 16, 16, 12))
        D, H, W = 16, 16, 12
        lo = np.array([0, 0, 0])
        hi = np.array([D, H, W])
        sub, origin = _read_npy_slab(path, hdr, arr.shape, lo, hi)
        np.testing.assert_array_equal(sub[0], arr[0])

    def test_dtype_is_float32(self, tmp_path, rng):
        arr, path, hdr = self._make_npy(tmp_path, rng)
        lo = np.array([0, 0, 0])
        hi = np.array([8, 8, 8])
        sub, _ = _read_npy_slab(path, hdr, arr.shape, lo, hi)
        assert sub.dtype == np.float32

    def test_result_is_c_contiguous(self, tmp_path, rng):
        arr, path, hdr = self._make_npy(tmp_path, rng)
        lo = np.array([0, 2, 4])
        hi = np.array([8, 10, 12])
        sub, _ = _read_npy_slab(path, hdr, arr.shape, lo, hi)
        assert sub.flags["C_CONTIGUOUS"]

    def test_cached_reader_does_not_reread_overlapping_z_planes(self, tmp_path, rng):
        arr, path, hdr = self._make_npy(tmp_path, rng, shape=(1, 16, 16, 16))
        cache = {}

        first, _ = _read_npy_slab_cached(
            cache,
            path,
            hdr,
            arr.shape,
            np.array([2, 0, 0]),
            np.array([10, 16, 16]),
        )
        second, _ = _read_npy_slab_cached(
            cache,
            path,
            hdr,
            arr.shape,
            np.array([6, 0, 0]),
            np.array([14, 16, 16]),
        )

        np.testing.assert_array_equal(first[0], arr[0, 2:10])
        np.testing.assert_array_equal(second[0], arr[0, 6:14])
        cached_z_planes = sum(entry["z1"] - entry["z0"] for entry in cache[path])
        assert cached_z_planes == 12


# ---------------------------------------------------------------------------
# Partial-read path integration
# ---------------------------------------------------------------------------


class TestPartialReadPath:
    def _make_metatensor_with_npy_meta(self, tmp_path, rng, shape=(1, 40, 40, 30)):
        """Save a float32 array as .npy and return a MetaTensor with _npy_path/_npy_header_size."""
        arr = rng.random(shape, dtype=np.float32)
        npy_path = tmp_path / "vol.npy"
        np.save(npy_path, arr)
        header_size = npy_path.stat().st_size - arr.nbytes

        t = torch.from_numpy(np.load(npy_path, mmap_mode="r"))
        mt = MetaTensor(t, affine=torch.eye(4, dtype=torch.float64))
        mt.meta["_npy_path"] = str(npy_path)
        mt.meta["_npy_header_size"] = header_size
        return mt, arr

    def test_partial_read_path_is_invoked(self, tmp_path, rng):
        """_read_npy_slab_cached must be called when _npy_path is present in meta."""
        from unittest.mock import patch

        mt, _ = self._make_metatensor_with_npy_meta(tmp_path, rng)
        sample = {"img": mt}
        tf = mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True)
        sample = tf(sample)

        import monai_npy.backend as _backend_module

        call_count = []
        original_read = _backend_module._read_npy_slab_cached

        def counting_read(*args, **kwargs):
            call_count.append(1)
            return original_read(*args, **kwargs)

        with patch.object(
            _backend_module, "_read_npy_slab_cached", side_effect=counting_read
        ):
            with ScipyLazyBackend():
                _lazy_functional.apply_pending(sample["img"])

        assert (
            len(call_count) == 1
        ), "_read_npy_slab_cached was not called exactly once"

    @pytest.mark.parametrize("resolve_io", ["slab", "full"])
    def test_cached_integer_chain_matches_monai_lazy_and_eager(
        self, tmp_path, rng, resolve_io
    ):
        """cached crop, flip, and rotation must use MONAI's exact patch path."""
        from unittest.mock import patch

        mt, arr = self._make_metatensor_with_npy_meta(tmp_path, rng)
        lazy_expected = {
            "img": MetaTensor(
                torch.from_numpy(arr.copy()),
                affine=torch.eye(4, dtype=torch.float64),
            )
        }
        eager_expected = deepcopy(lazy_expected)
        lazy_transforms = [
            mT.CenterSpatialCropd(KEYS, roi_size=[16, 12, 10], lazy=True),
            mT.Flipd(KEYS, spatial_axis=0, lazy=True),
            mT.Rotate90d(KEYS, k=1, spatial_axes=(0, 1), lazy=True),
        ]
        eager_transforms = [
            mT.CenterSpatialCropd(KEYS, roi_size=[16, 12, 10], lazy=False),
            mT.Flipd(KEYS, spatial_axis=0, lazy=False),
            mT.Rotate90d(KEYS, k=1, spatial_axes=(0, 1), lazy=False),
        ]
        cached_sample = {"img": mt}
        for transform in lazy_transforms:
            cached_sample = transform(cached_sample)
            lazy_expected = transform(lazy_expected)
        for transform in eager_transforms:
            eager_expected = transform(eager_expected)

        import monai_npy.backend as backend_module

        with (
            patch.object(
                backend_module,
                "_monai_resample",
                wraps=backend_module._monai_resample,
            ) as monai_resample,
            patch.object(
                backend_module.scipy.ndimage,
                "affine_transform",
                wraps=backend_module.scipy.ndimage.affine_transform,
            ) as scipy_affine,
        ):
            with ScipyLazyBackend(resolve_io=resolve_io):
                result, _ = _lazy_functional.apply_pending(cached_sample["img"])

        lazy_result, _ = _lazy_functional.apply_pending(lazy_expected["img"])

        assert monai_resample.call_count == 1
        assert tuple(monai_resample.call_args.args[0].shape) == (1, 16, 12, 10)
        scipy_affine.assert_not_called()
        torch.testing.assert_close(
            result.as_tensor(),
            lazy_result.as_tensor(),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            result.as_tensor(),
            eager_expected["img"].as_tensor(),
            atol=0,
            rtol=0,
        )

    def test_partial_read_cache_reuses_identical_slab(self, tmp_path, rng):
        """repeated patches from one npy file should reuse the context slab cache."""
        mt_a, _ = self._make_metatensor_with_npy_meta(tmp_path, rng)
        mt_b = MetaTensor(mt_a.as_tensor(), affine=mt_a.affine)
        mt_b.meta = mt_a.meta.copy()

        transforms = [
            mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
            mT.CenterSpatialCropd(KEYS, roi_size=[16, 16, 12], lazy=True),
        ]
        sample_a = {"img": mt_a}
        sample_b = {"img": mt_b}
        for transform in transforms:
            sample_a = transform(sample_a)
            sample_b = transform(sample_b)

        backend = ScipyLazyBackend()
        with backend:
            out_a, _ = _lazy_functional.apply_pending(sample_a["img"])
            out_b, _ = _lazy_functional.apply_pending(sample_b["img"])

        assert sum(len(entries) for entries in backend._slab_cache.values()) == 1
        torch.testing.assert_close(out_a.as_tensor(), out_b.as_tensor())

    def test_counted_cache_evicts_after_last_planned_access(self, tmp_path, rng):
        """batch workers should keep a cached volume only until its last access."""
        mt_a, _ = self._make_metatensor_with_npy_meta(tmp_path, rng)
        mt_b = MetaTensor(mt_a.as_tensor(), affine=mt_a.affine)
        mt_b.meta = mt_a.meta.copy()
        npy_path = mt_a.meta["_npy_path"]

        transforms = [
            mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
            mT.CenterSpatialCropd(KEYS, roi_size=[16, 16, 12], lazy=True),
        ]
        sample_a = {"img": mt_a}
        sample_b = {"img": mt_b}
        for transform in transforms:
            sample_a = transform(sample_a)
            sample_b = transform(sample_b)

        backend = ScipyLazyBackend(cache_counts={npy_path: 2})
        with backend:
            out_a, _ = _lazy_functional.apply_pending(sample_a["img"])
            assert npy_path in backend._slab_cache
            out_b, _ = _lazy_functional.apply_pending(sample_b["img"])

        assert backend._slab_cache == {}
        assert backend.cache_counts == {}
        torch.testing.assert_close(out_a.as_tensor(), out_b.as_tensor())

    def test_partial_read_matches_full_mmap_numerically(self, tmp_path, rng):
        """Partial-read output must match the full mmap output within float32 tolerance."""
        arr = rng.random((1, 40, 40, 30), dtype=np.float32)
        npy_path = tmp_path / "vol.npy"
        np.save(npy_path, arr)
        header_size = npy_path.stat().st_size - arr.nbytes

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mmap = np.load(npy_path, mmap_mode="r")

        affine = torch.eye(4, dtype=torch.float64)

        # MetaTensor with partial-read metadata
        mt_partial = MetaTensor(torch.from_numpy(mmap.copy()), affine=affine)
        mt_partial.meta["_npy_path"] = str(npy_path)
        mt_partial.meta["_npy_header_size"] = header_size

        # MetaTensor without (forces full mmap fallback)
        mt_full = MetaTensor(torch.from_numpy(mmap.copy()), affine=affine)

        tf = mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True)

        sample_p = tf({"img": mt_partial})
        sample_f = tf({"img": mt_full})

        with ScipyLazyBackend():
            out_partial, _ = _lazy_functional.apply_pending(sample_p["img"])
        with ScipyLazyBackend():
            out_full, _ = _lazy_functional.apply_pending(sample_f["img"])

        torch.testing.assert_close(
            out_partial.as_tensor().float(),
            out_full.as_tensor().float(),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_partial_read_not_invoked_without_npy_meta(self, tmp_path, rng):
        """Fallback (full mmap) path must not call _read_npy_slab."""
        from unittest.mock import patch

        mt = make_metatensor((1, 40, 40, 30), rng=rng)
        assert "_npy_path" not in mt.meta
        sample = {"img": mt}
        tf = mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True)
        sample = tf(sample)

        import monai_npy.backend as _backend_module

        call_count = []
        original_read = _backend_module._read_npy_slab

        def counting_read(*args, **kwargs):
            call_count.append(1)
            return original_read(*args, **kwargs)

        with patch.object(_backend_module, "_read_npy_slab", side_effect=counting_read):
            with ScipyLazyBackend():
                _lazy_functional.apply_pending(sample["img"])

        assert len(call_count) == 0, "_read_npy_slab should not be called without _npy_path"

    def test_output_shape_is_correct(self, tmp_path, rng):
        """Partial-read path must produce the expected output shape."""
        mt, _ = self._make_metatensor_with_npy_meta(tmp_path, rng, shape=(1, 40, 40, 30))
        tfs = [
            mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
            mT.RandSpatialCropd(KEYS, roi_size=[16, 16, 12], random_size=False, lazy=True),
        ]
        tfs[1].set_random_state(seed=0)
        sample = {"img": mt}
        for tf in tfs:
            sample = tf(sample)

        with ScipyLazyBackend():
            result, _ = _lazy_functional.apply_pending(sample["img"])

        assert result.shape == (1, 16, 16, 12)


# ---------------------------------------------------------------------------
# Comprehensive numerical correctness: scipy vs MONAI/torch
#
# These tests document and verify the known acceptable tolerance (atol=1e-2)
# between scipy.ndimage.affine_transform and torch.nn.functional.grid_sample.
# Both implement linear interpolation but with different coordinate conventions
# and border handling — this is an inherent algorithmic difference, not a bug.
#
# Key questions verified:
#   1. The difference never exceeds 1e-2 across all 7 discrete training spacings.
#   2. Composed (fused) transforms stay within the same tolerance.
#   3. The NpyPersistentDataset partial-read path does not introduce additional
#      error beyond the baseline scipy/torch difference.
#   4. Partial reads are numerically identical to full-volume scipy (same algo,
#      different data extent) to float32 precision.
# ---------------------------------------------------------------------------


class TestComprehensiveNumericalCorrectness:
    """
    Scipy vs MONAI-torch allclose across the full range of training-relevant
    transform configurations.

    atol=1e-2 is the expected and acceptable tolerance between the two backends:
    scipy uses pixel-center coordinates; torch grid_sample uses align_corners=False
    with range-based normalization.  Neither is more "correct" — they differ in
    boundary interpretation by up to ~1% of the value range.
    """

    ATL = 1e-2

    # The 7 discrete spacings used in the group_discdep training config
    TRAINING_PIXDIMS = [0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]

    @pytest.mark.parametrize("pixdim", [0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0])
    def test_all_training_spacings_allclose(self, rng, pixdim):
        """
        Scipy and torch must agree within 1e-2 at every discrete spacing used
        in training.  Source volume at 1mm isotropic, output crop 16³.
        """
        img = make_metatensor((1, 64, 64, 48), spacing=(1.0, 1.0, 1.0), rng=rng)
        tfs = [
            mT.Spacingd(KEYS, pixdim=[pixdim] * 3, mode="trilinear", lazy=True),
            mT.RandSpatialCropd(KEYS, roi_size=[16, 16, 12], random_size=False, lazy=True),
        ]
        tfs[1].set_random_state(seed=0)
        torch_out = _apply(tfs, img.clone(), use_scipy=False)

        tfs[1].set_random_state(seed=0)
        scipy_out = _apply(tfs, img.clone(), use_scipy=True)

        assert torch_out.shape == scipy_out.shape, f"shape mismatch at pixdim={pixdim}"
        assert _close(torch_out, scipy_out, atol=self.ATL, rtol=self.ATL), (
            f"values not allclose (atol={self.ATL}) at pixdim={pixdim}; "
            f"max diff = {(torch_out.float() - scipy_out.float()).abs().max().item():.6f}"
        )

    def test_full_augmentation_chain_allclose(self, rng):
        """
        Full lazy spatial augmentation chain must stay within atol=1e-2.
        """
        img = make_metatensor((1, 64, 64, 48), spacing=(1.0, 1.0, 1.0), rng=rng)
        tfs = [
            mT.Spacingd(KEYS, pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
            mT.RandSpatialCropd(KEYS, roi_size=[14, 14, 10], random_size=False, lazy=True),
            mT.ResizeWithPadOrCropd(KEYS, spatial_size=[16, 16, 12], lazy=True),
            mT.RandFlipd(KEYS, prob=1.0, spatial_axis=0, lazy=True),
            mT.RandFlipd(KEYS, prob=1.0, spatial_axis=1, lazy=True),
            mT.RandRotate90d(KEYS, prob=1.0, max_k=1, lazy=True),
            mT.RandAffined(
                KEYS,
                prob=1.0,
                rotate_range=[0.1, 0.1, 0.1],
                shear_range=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
                translate_range=[1.0, 1.0, 1.0],
                scale_range=[0.1, 0.1, 0.1],
                lazy=True,
            ),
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
        assert _close(torch_out, scipy_out, atol=self.ATL, rtol=self.ATL), (
            f"max diff = {(torch_out.float() - scipy_out.float()).abs().max().item():.6f}"
        )

    @pytest.mark.parametrize("pixdim", [0.75, 1.0, 2.0, 5.0])
    def test_border_crop_allclose(self, rng, pixdim):
        """
        Crop at the volume boundary (offset = 0 → patch anchored at origin) must
        stay within tolerance.  Border voxels are where scipy and torch differ most.
        """
        img = make_metatensor((1, 64, 64, 48), spacing=(1.0, 1.0, 1.0), rng=rng)
        tfs = [
            mT.Spacingd(KEYS, pixdim=[pixdim] * 3, mode="trilinear", lazy=True),
            # Anchor crop at origin: set seed so random offset is minimal
            mT.RandSpatialCropd(KEYS, roi_size=[8, 8, 8], random_size=False, lazy=True),
        ]
        tfs[1].set_random_state(seed=999)
        torch_out = _apply(tfs, img.clone(), use_scipy=False)

        tfs[1].set_random_state(seed=999)
        scipy_out = _apply(tfs, img.clone(), use_scipy=True)

        assert torch_out.shape == scipy_out.shape
        assert _close(torch_out, scipy_out, atol=self.ATL, rtol=self.ATL)

    def test_npy_cache_scipy_matches_direct_monai_torch(self, tmp_path, rng):
        """
        Full pipeline allclose: NpyPersistentDataset + ScipyLazyBackend ≈
        direct MONAI torch lazy resolution.

        This is the end-to-end test that exercises:
          cache write → mmap load → lazy Spacingd + Cropd → apply_pending
        """
        raw_data = [
            {
                "c1": make_metatensor((1, 40, 40, 30), spacing=(1.0, 1.0, 1.0), rng=rng),
                "c2": make_metatensor((1, 40, 40, 30), spacing=(1.0, 1.0, 1.0), rng=rng),
                "id": 0,
            }
        ]
        base_tf = mT.Compose(
            [mT.EnsureTyped(["c1", "c2"], dtype=torch.float32, track_meta=True)]
        )

        npy_dir = tmp_path / "npy"
        npy_dir.mkdir()

        npy_ds = MemmappedPersistentDataset(raw_data, transform=base_tf, cache_dir=npy_dir, track_meta=True, weights_only=False)

        npy_item = npy_ds[0]
        expected_item = base_tf(deepcopy(raw_data[0]))

        for key in ("c1", "c2"):
            tfs = [
                mT.Spacingd([key], pixdim=[2.0, 2.0, 2.0], mode="trilinear", lazy=True),
                mT.RandSpatialCropd([key], roi_size=[16, 16, 12], random_size=False, lazy=True),
            ]
            tfs[1].set_random_state(seed=3)

            npy_sample = {key: npy_item[key]}
            for tf in tfs:
                npy_sample = tf(npy_sample)
            with ScipyLazyBackend():
                npy_out, _ = _lazy_functional.apply_pending(npy_sample[key])

            tfs[1].set_random_state(seed=3)
            expected_sample = {key: expected_item[key]}
            for tf in tfs:
                expected_sample = tf(expected_sample)
            expected_out, _ = _lazy_functional.apply_pending(expected_sample[key])

            torch.testing.assert_close(
                npy_out.as_tensor().float(),
                expected_out.as_tensor().float(),
                atol=self.ATL,
                rtol=self.ATL,
                msg=f"npy+scipy vs direct torch disagreement for key={key}",
            )

    @pytest.mark.parametrize("pixdim", [0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0])
    def test_partial_read_identical_to_full_volume_scipy(self, tmp_path, rng, pixdim):
        """
        The partial-read path (slab, via _npy_path in meta) must produce values
        numerically identical to the full-volume scipy path at every training spacing.

        This is a tighter test (atol=1e-5) because both paths use the same scipy
        algorithm — any difference would indicate a bug in bbox computation or
        offset adjustment.
        """
        arr = rng.random((1, 40, 40, 30), dtype=np.float32)
        npy_path = tmp_path / f"vol_{pixdim}.npy"
        np.save(npy_path, arr)
        header_size = npy_path.stat().st_size - arr.nbytes

        affine = torch.eye(4, dtype=torch.float64)

        # MetaTensor with partial-read metadata
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mmap = np.load(npy_path, mmap_mode="r")

        mt_partial = MetaTensor(torch.from_numpy(mmap.copy()), affine=affine)
        mt_partial.meta["_npy_path"] = str(npy_path)
        mt_partial.meta["_npy_header_size"] = header_size

        # MetaTensor without — forces full fallback path
        mt_full = MetaTensor(torch.from_numpy(mmap.copy()), affine=affine)

        tfs = [
            mT.Spacingd(KEYS, pixdim=[pixdim] * 3, mode="trilinear", lazy=True),
            mT.RandSpatialCropd(KEYS, roi_size=[16, 16, 12], random_size=False, lazy=True),
        ]
        tfs[1].set_random_state(seed=5)
        sample_p = {"img": mt_partial}
        for tf in tfs:
            sample_p = tf(sample_p)

        tfs[1].set_random_state(seed=5)
        sample_f = {"img": mt_full}
        for tf in tfs:
            sample_f = tf(sample_f)

        with ScipyLazyBackend():
            out_partial, _ = _lazy_functional.apply_pending(sample_p["img"])
        with ScipyLazyBackend():
            out_full, _ = _lazy_functional.apply_pending(sample_f["img"])

        assert out_partial.shape == out_full.shape, (
            f"shape mismatch at pixdim={pixdim}: partial {out_partial.shape} vs full {out_full.shape}"
        )
        torch.testing.assert_close(
            out_partial.as_tensor().float(),
            out_full.as_tensor().float(),
            atol=1e-5,
            rtol=1e-5,
            msg=f"partial-read path diverges from full-volume path at pixdim={pixdim}",
        )
