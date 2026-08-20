import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def infer_negatives_per_positive(cfg):
    """infer the training class ratio from the configured pair construction.

    this keeps the sampling prior next to the model that uses it for PMI.
    """
    neg_construction_cfg = cfg.train.data_pipeline.neg_construction
    if neg_construction_cfg.mode == "random":
        n_constructed_negatives = int(
            neg_construction_cfg.random.n_negatives_per_positive
        )
    elif neg_construction_cfg.mode == "derange":
        n_constructed_negatives = 1
    elif neg_construction_cfg.mode == "all":
        group_size = int(cfg.train.data_pipeline.grouping.group_size)
        if group_size == -1:
            group_size = int(cfg.train.micro_batch_size)
        n_constructed_negatives = group_size - 1
    else:
        raise ValueError(
            f"Unsupported negative construction mode: {neg_construction_cfg.mode}"
        )

    n_direct_negatives = int(
        cfg.train.data_pipeline.deformed_negative_pairs.n_copies_per_positive
    )
    n_negatives = n_constructed_negatives + n_direct_negatives
    assert n_negatives >= 1, "SigLIP requires at least one negative per positive"
    return n_negatives


def p_joint(logits):
    """turn joint-versus-product logits into joint probabilities."""
    return torch.sigmoid(logits)


class _ValidResNetBlock3D(nn.Module):
    """apply a basic residual block with two valid convolutions.

    each convolution grows the receptive field by one voxel per side, so the skip is cropped.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=0,
            bias=False,
        )
        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=3,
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

    def forward(self, volumes):
        residual = volumes[..., 2:-2, 2:-2, 2:-2]
        residual = self.residual_projection(residual)

        features = self.activation(self.conv1(volumes))
        features = self.conv2(features)
        return self.activation(features + residual)


def _stage_channels(embedding_dim):
    return tuple(max(1, embedding_dim // divisor) for divisor in (8, 4, 2, 1))


class FullyConvolutional3DSigLIP(nn.Module):
    """encode every valid 33-cubed window with one shared 3d ResNet."""

    receptive_field = 33

    def __init__(
        self,
        embedding_dim,
        n_negatives_per_positive,
        siglip_temp_init,
        siglip_temp_learnable,
        siglip_bias_init,
        siglip_bias_learnable,
    ):
        super().__init__()
        assert embedding_dim >= 1, "embedding_dim must be positive"
        assert n_negatives_per_positive >= 1, "training requires negative pairs"
        assert siglip_temp_init > 0.0, "siglip_temp.init must be positive"

        self.embedding_dim = embedding_dim
        self.stage_channels = _stage_channels(embedding_dim)

        # Spatial normalization would make each embedding depend on voxels outside
        # its 33-cubed window through the normalization statistics.
        stages = []
        in_channels = 1
        for out_channels in self.stage_channels:
            stages.append(
                nn.Sequential(
                    _ValidResNetBlock3D(in_channels, out_channels),
                    _ValidResNetBlock3D(out_channels, out_channels),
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
        self.siglip_bias = nn.Parameter(
            torch.tensor(float(siglip_bias_init)),
            requires_grad=siglip_bias_learnable,
        )

        pi = 1.0 / (n_negatives_per_positive + 1)
        self.register_buffer("pi", torch.tensor(pi))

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

    def encode(self, volumes):
        """return one dense embedding for every valid 33-cubed input window."""
        features = self.residual_stages(volumes)
        return self.embedding_projection(features)

    def encode_padded(self, volumes):
        """zero-pad volumes so every input voxel receives one embedding."""
        radius = self.receptive_field // 2
        padded_volumes = F.pad(volumes, (radius,) * 6, value=0.0)
        return self.encode(padded_volumes)

    def encode_multiple(self, multiple_volumes):
        """encode several batches together and restore their batch grouping."""
        batch_sizes = [volumes.shape[0] for volumes in multiple_volumes]
        embeddings = self.encode(torch.cat(multiple_volumes, dim=0))
        return torch.split(embeddings, batch_sizes, dim=0)

    def logit(self, first_embeddings, second_embeddings):
        """return calibrated SigLIP logits for channel-first embedding tensors."""
        first_embeddings = F.normalize(first_embeddings, dim=1)
        second_embeddings = F.normalize(second_embeddings, dim=1)
        dot_product = (first_embeddings * second_embeddings).sum(
            dim=1,
            keepdim=True,
        )
        return self.siglip_temp * dot_product + self.siglip_bias

    def pmi(self, logits):
        """PMI estimate (log density ratio of joint vs product of marginals).

        this module stores the ratio of positive to negative samples it saw during training and corrects the estimates accordingly.
        """
        return logits - torch.log(self.pi / (1.0 - self.pi))


def main():
    torch.manual_seed(0)
    net = FullyConvolutional3DSigLIP(
        embedding_dim=8,
        n_negatives_per_positive=31,
        siglip_temp_init=10.0,
        siglip_temp_learnable=True,
        siglip_bias_init=-10.0,
        siglip_bias_learnable=True,
    ).eval()
    patch = torch.randn(1, 1, 33, 33, 33)

    # the same patch in different surroundings
    first_padded_patch = F.pad(
        patch,
        (4, 2, 3, 5, 2, 6),
        value=-2.0,
    )
    second_padded_patch = F.pad(
        patch,
        (1, 5, 6, 2, 4, 4),
        value=3.0,
    )

    # the same patch with some values at the border changed
    modified_patch = patch.clone()
    modified_patch[0, 0, 0, 0, :] += 10_000.0
    modified_padded_patch = F.pad(
        modified_patch,
        (4, 2, 3, 5, 2, 6),
        value=-2.0,
    )

    with torch.no_grad():
        first_embeddings = net.encode(first_padded_patch)
        second_embeddings = net.encode(second_padded_patch)
        modified_embeddings = net.encode(modified_padded_patch)

    print("embedding batch shape:", first_embeddings.shape)

    first_center_embedding = first_embeddings[0, :, 2, 3, 4]
    second_center_embedding = second_embeddings[0, :, 4, 6, 1]
    eq = torch.equal(
        first_center_embedding,
        second_center_embedding,
    )

    modified_center_embedding = modified_embeddings[0, :, 2, 3, 4]
    eq_modified = torch.equal(
        first_center_embedding,
        modified_center_embedding,
    )

    print(f"center embeddings are equal: {eq}")
    print(f"first embedding: {first_center_embedding}")
    print(f"second embedding: {second_center_embedding}")
    print(f"embedding with modified border voxel is equal (should be False): {eq_modified}")
    print(f"modified embedding: {modified_center_embedding}")


if __name__ == "__main__":
    main()
