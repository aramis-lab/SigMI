import torch
import torch.nn as nn
import monai


class Discriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        emb_dim = cfg.discriminator.embedding_dim

        # encoder
        if cfg.discriminator.encoder.type == "densenet121":
            self.encoder = monai.networks.nets.DenseNet121(
                spatial_dims=3,
                in_channels=1,
                out_channels=emb_dim,
            )
        else:
            raise ValueError(f"Unsupported encoder type: {emb_dim}")

        # discriminator head
        self.disc_head = nn.Sequential(
            nn.Linear(in_features=emb_dim * 2, out_features=emb_dim),
            nn.ReLU(),
            nn.Linear(in_features=emb_dim, out_features=1),
            nn.Sigmoid(),
        )

    def encode(self, imgs):
        """
        use this for all modalities
        """
        # imgs: (B, C, H, W, D)
        return self.encoder(imgs)  # (B, emb_dim)

    def discriminate(self, a, b):
        # a, b: (B, emb_dim)
        x = torch.cat([a, b], dim=-1)  # (B, emb_dim * 2)
        return self.disc_head(x)  # (B, 1)

    def forward(self, x):
        raise NotImplementedError("Use encode() and discriminate()")
