import matplotlib.pyplot as plt
import torch

from train.log import _build_gt_reconstruction_figure


def test_reconstruction_figure_pairs_gt_and_reconstruction_with_shared_bounds():
    gt_1 = torch.full((1, 4, 4, 4), -2.0)
    reconstruction_1 = torch.full((1, 4, 4, 4), 5.0)
    gt_2 = torch.full((1, 4, 4, 4), 0.25)
    reconstruction_2 = torch.full((1, 4, 4, 4), 0.75)

    fig = _build_gt_reconstruction_figure(
        gt_1=gt_1,
        reconstruction_1=reconstruction_1,
        gt_2=gt_2,
        reconstruction_2=reconstruction_2,
        example_idx=0,
    )

    row_1_axes = fig.axes[:3]
    row_2_axes = fig.axes[3:]

    for ax in row_1_axes:
        image = ax.images[0]
        assert image.get_clim() == (-2.0, 5.0)
        assert image.get_array().shape == (4, 8)
        assert torch.equal(torch.as_tensor(image.get_array()[:, :4]), gt_1[0, 2])
        assert torch.equal(
            torch.as_tensor(image.get_array()[:, 4:]),
            reconstruction_1[0, 2],
        )

    for ax in row_2_axes:
        assert ax.images[0].get_clim() == (0.25, 0.75)

    plt.close(fig)
