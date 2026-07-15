import numpy as np
import torch

from eval.registration.visualization import _reorient_to_ras, _viewer_mid_slices


def test_reorient_to_ras_corrects_native_superior_inferior_flip():
    canonical_xyz = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    native_xyz = np.flip(canonical_xyz, axis=2).copy()
    native_dhw = torch.from_numpy(native_xyz).permute(2, 1, 0)
    native_affine = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    reoriented = _reorient_to_ras(native_dhw, native_affine)

    np.testing.assert_array_equal(reoriented, canonical_xyz)


def test_viewer_slices_use_anatomical_axes():
    image_xyz = np.arange(3 * 5 * 7).reshape(3, 5, 7)

    slices = dict(_viewer_mid_slices(image_xyz))

    np.testing.assert_array_equal(slices["axial"], image_xyz[:, :, 3].T)
    np.testing.assert_array_equal(slices["coronal"], image_xyz[:, 2, :].T)
    np.testing.assert_array_equal(slices["sagittal"], image_xyz[1, :, :].T)
