from icon_registration.losses import SquaredLNCC
from icon_registration.mermaidlite import compute_warped_image_multiNC
import pytest
import torch

from eval.registration.multigradicon_masking import OverlapSimilarity, overlap_mask


def _grid(shape):
    return torch.stack(torch.meshgrid(
        *(torch.linspace(0, 1, size) for size in shape), indexing="ij",
    ))[None]


def test_reverse_support_moves_with_us_and_excludes_extrapolation():
    shape = (9, 11, 13)
    us_mask = torch.zeros(1, 1, *shape)
    us_mask[:, :, 3:6, 3:8, 4:9] = 1
    mri_mask = torch.ones_like(us_mask)
    grid = _grid(shape)
    spacing = [1 / (size - 1) for size in shape]
    translated = grid.clone()
    translated[:, 0] += spacing[0]
    reverse = overlap_mask(us_mask, mri_mask, translated, spacing)
    expected = torch.zeros_like(us_mask, dtype=torch.bool)
    expected[:, :, 2:5, 3:8, 4:9] = True
    assert torch.equal(reverse, expected)
    assert not torch.equal(reverse, us_mask.bool())
    forward = overlap_mask(mri_mask, us_mask, translated, spacing)
    assert torch.equal(forward, us_mask.bool())
    all_valid = overlap_mask(mri_mask, mri_mask, translated, spacing)
    assert not all_valid[:, :, -1].any()
    assert all_valid[:, :, :-1].all()


def test_masked_loss_and_translation_gradient_match_valid_support_mean():
    torch.set_num_threads(1)
    shape = (9, 11, 13)
    grid = _grid(shape)
    spacing = [1 / (size - 1) for size in shape]
    generator = torch.Generator().manual_seed(42)
    mri = torch.rand(1, 1, *shape, generator=generator, requires_grad=True)
    us = torch.rand(1, 1, *shape, generator=generator)
    us_mask = torch.zeros_like(us)
    us_mask[:, :, 3:6, 3:8, 4:9] = 1
    mri_mask = torch.ones_like(mri)
    translation = torch.tensor(1.5 * spacing[0], requires_grad=True)
    offset = torch.stack((translation, translation * 0, translation * 0)).view(1, 3, 1, 1, 1)
    coordinates = grid + offset
    owner = Owner()
    owner.similarity = SquaredLNCC(sigma=1)
    owner.spacing = spacing
    owner.phi_AB_vectorfield = coordinates
    owner.phi_BA_vectorfield = grid - offset
    wrapper = OverlapSimilarity(owner)
    wrapper.masks = (mri_mask, us_mask)
    warped_mri = compute_warped_image_multiNC(mri, coordinates, spacing, 1, zero_boundary=True)
    actual = wrapper(warped_mri, us, us_mask)
    valid = overlap_mask(mri_mask, us_mask, coordinates, spacing)
    expected = 1 - owner.similarity.calculate_lncc(warped_mri, us).square()[valid].mean()
    torch.testing.assert_close(actual, expected)
    actual_gradient = torch.autograd.grad(actual, translation, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected, translation, retain_graph=True)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert actual_gradient.abs() > 1e-6
    mri_gradient = torch.autograd.grad(actual, mri, retain_graph=True)[0]
    assert mri_gradient[~us_mask.bool()].abs().sum() > 0
    warped_us = compute_warped_image_multiNC(us, grid - offset, spacing, 1, zero_boundary=True)
    reverse = wrapper(warped_us, mri, mri_mask)
    valid_reverse = overlap_mask(us_mask, mri_mask, grid - offset, spacing)
    expected_reverse = 1 - owner.similarity.calculate_lncc(warped_us, mri).square()[valid_reverse].mean()
    torch.testing.assert_close(reverse, expected_reverse)


class Owner:
    pass


def test_empty_overlap_fails_instead_of_producing_a_background_objective():
    shape = (5, 6, 7)
    owner = Owner()
    owner.similarity = SquaredLNCC(sigma=1)
    owner.spacing = [1 / (size - 1) for size in shape]
    owner.phi_AB_vectorfield = _grid(shape) + 2
    owner.phi_BA_vectorfield = _grid(shape) - 2
    image = torch.ones(1, 1, *shape)
    wrapper = OverlapSimilarity(owner)
    wrapper.masks = (image, image)
    with pytest.raises(AssertionError, match="no valid image overlap"):
        wrapper(image, image, image)
