import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def infer_negatives_per_positive(cfg):
    """infer the fixed training prior from the pair matrix size."""
    n_negatives = int(cfg.train.micro_batch_size) - 1
    assert n_negatives >= 1, "SigLIP requires at least one negative per positive"
    return n_negatives


def p_joint(pmi, pi_test):
    """turn PMI into a joint posterior under the test-time class prior."""
    assert isinstance(pi_test, float) and 0.0 < pi_test < 1.0
    prior_log_odds = math.log(pi_test / (1.0 - pi_test))
    return torch.sigmoid(pmi + prior_log_odds)


class _ValidResNetBlock3D(nn.Module):
    """apply a basic residual block with two valid convolutions.

    the skip is center-cropped to match the spatial support of both convolutions.
    """

    def __init__(self, in_channels, out_channels, kernel_sizes):
        super().__init__()
        self.crop_radius = sum(kernel - 1 for kernel in kernel_sizes) // 2
        self.conv1 = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_sizes[0],
            stride=1,
            padding=0,
            bias=False,
        )
        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=kernel_sizes[1],
            stride=1,
            padding=0,
            bias=False,
        )
        if in_channels == out_channels:
            self.residual_projection = nn.Identity()
        else:
            self.residual_projection = nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, volumes, output_stride=1):
        radius = self.crop_radius
        residual = volumes
        if radius > 0:
            residual = residual[..., radius:-radius, radius:-radius, radius:-radius]
        residual = residual[
            ...,
            ::output_stride,
            ::output_stride,
            ::output_stride,
        ]
        residual = self.residual_projection(residual)

        features = self.activation(self.conv1(volumes))
        features = F.conv3d(
            features,
            self.conv2.weight,
            bias=None,
            stride=output_stride,
        )
        return self.activation(features + residual)


def _stage_channels(embedding_dim):
    return tuple(max(1, embedding_dim // divisor) for divisor in (8, 4, 2, 1))


class FullyConvolutional3DSigLIP(nn.Module):
    """encode independent local windows with a shared valid-convolution 3d ResNet."""

    def __init__(
        self,
        embedding_dim,
        n_negatives_per_positive,
        siglip_temp_init,
        siglip_temp_learnable,
        siglip_bias_init,
        siglip_bias_learnable,
        blocks_per_stage=2,
        stage_channels=None,
        kernel_sizes=(3, 3),
        pointwise_second_block=False,
        loss="siglip",
    ):
        super().__init__()
        assert embedding_dim >= 1, "embedding_dim must be positive"
        assert n_negatives_per_positive >= 1, "training requires negative pairs"
        assert siglip_temp_init > 0.0, "siglip_temp.init must be positive"

        assert loss in ("siglip", "infonce")
        self.loss = loss
        self.embedding_dim = embedding_dim
        assert isinstance(blocks_per_stage, int) and blocks_per_stage >= 1
        self.blocks_per_stage = blocks_per_stage
        self.pointwise_second_block = pointwise_second_block
        assert not pointwise_second_block or blocks_per_stage == 2
        self.kernel_sizes = tuple(kernel_sizes)
        assert len(self.kernel_sizes) == 2
        assert all(isinstance(k, int) and k >= 1 and k % 2 == 1 for k in self.kernel_sizes)
        assert sum(self.kernel_sizes) > 2
        self.stage_channels = (
            _stage_channels(embedding_dim)
            if stage_channels is None else tuple(stage_channels)
        )
        assert len(self.stage_channels) == 4
        assert all(isinstance(width, int) and width >= 1 for width in self.stage_channels)
        self.receptive_field = (
            1 + sum(k - 1 for k in self.kernel_sizes)
            * len(self.stage_channels) * (1 if pointwise_second_block else blocks_per_stage)
        )

        # Spatial normalization would make each embedding depend on voxels outside
        # its receptive-field window through the normalization statistics.
        stages = []
        in_channels = 1
        for out_channels in self.stage_channels:
            stages.append(
                nn.Sequential(
                    _ValidResNetBlock3D(in_channels, out_channels, self.kernel_sizes),
                    *[
                        _ValidResNetBlock3D(
                            out_channels, out_channels,
                            (1, 1) if pointwise_second_block else self.kernel_sizes,
                        )
                        for _ in range(blocks_per_stage - 1)
                    ],
                )
            )
            in_channels = out_channels
        self.residual_stages = nn.Sequential(*stages)
        self.embedding_projection = nn.Conv3d(
            self.stage_channels[-1],
            embedding_dim,
            kernel_size=1,
        )

        self.siglip_log_temp = nn.Parameter(
            torch.tensor(math.log(float(siglip_temp_init))),
            requires_grad=siglip_temp_learnable,
        )
        if self.loss == "siglip":
            self.siglip_bias = nn.Parameter(
                torch.tensor(float(siglip_bias_init)),
                requires_grad=siglip_bias_learnable,
            )
        else:
            self.register_parameter("siglip_bias", None)

        pi_train = 1.0 / (n_negatives_per_positive + 1)
        self.register_buffer("pi_train", torch.tensor(pi_train))

        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @property
    def siglip_temp(self):
        return self.siglip_log_temp.exp()

    def encode(self, volumes, stride=1, pad=False):
        """encode every stride-th valid window without changing its receptive field.

        striding only the final spatial convolution makes this exactly equivalent
        to subsampling the dense embedding field, while avoiding its final dense
        layer.
        """
        assert isinstance(stride, int) and stride >= 1
        if pad:
            radius = self.receptive_field // 2
            volumes = F.pad(volumes, (radius,) * 6, value=0.0)
        features = volumes
        last_stage_index = len(self.residual_stages) - 1
        for stage_index, stage in enumerate(self.residual_stages):
            last_block_index = len(stage) - 1
            for block_index, block in enumerate(stage):
                block_stride = (
                    stride
                    if stage_index == last_stage_index
                    and block_index == last_block_index
                    else 1
                )
                features = block(features, output_stride=block_stride)
        return self.embedding_projection(features)

    def encode_multiple(self, multiple_volumes, stride=1, pad=False):
        """encode several batches together and restore their batch grouping."""
        batch_sizes = [volumes.shape[0] for volumes in multiple_volumes]
        embeddings = self.encode(
            torch.cat(multiple_volumes, dim=0),
            stride=stride,
            pad=pad,
        )
        return torch.split(embeddings, batch_sizes, dim=0)

    def logit(self, first_embeddings, second_embeddings):
        """return scaled cosine scores, adding bias only for sigmoid training."""
        first_embeddings = F.normalize(first_embeddings, dim=1)
        second_embeddings = F.normalize(second_embeddings, dim=1)
        dot_product = (first_embeddings * second_embeddings).sum(
            dim=1,
            keepdim=True,
        )
        scores = self.siglip_temp * dot_product
        if self.loss == "siglip":
            scores = scores + self.siglip_bias
        return scores

    def logit_matrix(self, first_embeddings, second_embeddings):
        """score every first embedding against every second embedding."""
        assert first_embeddings.shape[1:] == second_embeddings.shape[1:]
        first_embeddings = F.normalize(first_embeddings, dim=1)
        second_embeddings = F.normalize(second_embeddings, dim=1)
        dot_product = torch.einsum(
            "bcxyz,dcxyz->bdxyz",
            first_embeddings,
            second_embeddings,
        )
        scores = self.siglip_temp * dot_product
        if self.loss == "siglip":
            scores = scores + self.siglip_bias
        return scores

    def pmi(self, logits):
        """remove the sigmoid training prior or return raw infonce scores.

        raw infonce scores are similarity values, not calibrated PMI.
        """
        if self.loss == "infonce":
            return logits
        return logits - torch.log(
            self.pi_train / (1.0 - self.pi_train)
        )


def main():
    """some basic tests to demo the fully conv net when running this file as a script"""

    torch.manual_seed(0)
    net = FullyConvolutional3DSigLIP(
        embedding_dim=8,
        n_negatives_per_positive=31,
        siglip_temp_init=10.0,
        siglip_temp_learnable=True,
        siglip_bias_init=-math.log(31.0),
        siglip_bias_learnable=True,
    ).eval()
    patch = torch.randn(1, 1, 33, 33, 33)

    # the same patch in different surroundings yields the same embedding
    first_padded_patch = F.pad(
        patch,
        (4, 2, 3, 5, 2, 6),
        value=-2.0,
    )
    second_padded_patch = F.pad(
        patch,
        (1, 5, 6, 2, 4, 4),
        value=10_000.0,
    )
    with torch.no_grad():
        first_embeddings = net.encode(first_padded_patch)
        second_embeddings = net.encode(second_padded_patch)
    first_center_embedding = first_embeddings[0, :, 2, 3, 4]
    second_center_embedding = second_embeddings[0, :, 4, 6, 1]
    eq = torch.equal(
        first_center_embedding,
        second_center_embedding,
    )
    print(f"center embeddings are equal: {eq}")
    print("===")

    # the same patch with some values at the border changed yields a different embedding
    modified_patch = patch.clone()
    modified_patch[0, 0, 0, 0, :] += 10_000.0
    modified_padded_patch = F.pad(
        modified_patch,
        (4, 2, 3, 5, 2, 6),
        value=-2.0,
    )
    with torch.no_grad():
        modified_embeddings = net.encode(modified_padded_patch)
    modified_center_embedding = modified_embeddings[0, :, 2, 3, 4]
    eq_modified = torch.equal(
        first_center_embedding,
        modified_center_embedding,
    )
    print(
        "embedding with modified border voxel is equal (should be False): "
        f"{eq_modified}"
    )
    print("===")

    # strided encoding yields the same embeddings as dense encoding at every stride-th voxel
    with torch.no_grad():
        strided_volume = torch.randn(1, 1, 41, 42, 43)
        dense_embeddings = net.encode(strided_volume)
        stride_four_embeddings = net.encode(
            strided_volume,
            stride=4,
        )

    stride_four_matches_dense = torch.equal(
        stride_four_embeddings,
        dense_embeddings[..., ::4, ::4, ::4],
    )
    print(
        "stride-4 embeddings are equal to every fourth dense embedding: "
        f"{stride_four_matches_dense}"
    )
    print("===")

    # strided encoding yields the same embeddings for a patch in different surroundings
    first_strided_patch = F.pad(
        patch,
        (4, 3, 8, 1, 12, 2),
        value=-2.0,
    )
    second_strided_patch = F.pad(
        patch,
        (12, 1, 4, 7, 8, 6),
        value=10_000.0,
    )

    with torch.no_grad():
        first_strided_embedding = net.encode(
            first_strided_patch,
            stride=4,
        )[0, :, 3, 2, 1]
        second_strided_embedding = net.encode(
            second_strided_patch,
            stride=4,
        )[0, :, 2, 1, 3]
    strided_patch_is_local = torch.equal(
        first_strided_embedding,
        second_strided_embedding,
    )
    print(
        "stride-4 patch embeddings are equal in different surroundings: "
        f"{strided_patch_is_local}"
    )





if __name__ == "__main__":
    main()
