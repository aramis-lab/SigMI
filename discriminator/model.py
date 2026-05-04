import torch
import torch.nn as nn
import monai


class Discriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        emb_dim = cfg.discriminator.embedding_dim
        self.normalize_embeddings = cfg.discriminator.normalize_embeddings
        mlp_hidden_dim = cfg.discriminator.mlp.hidden_dim
        mlp_dropout = cfg.discriminator.mlp.dropout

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
            nn.Linear(in_features=emb_dim * 2, out_features=mlp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(mlp_dropout),
            nn.Linear(in_features=mlp_hidden_dim, out_features=mlp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(mlp_dropout),
            nn.Linear(in_features=mlp_hidden_dim, out_features=1),
            nn.Sigmoid(),
        )

    def encode_multiple(self, multiple_imgs):
        # list_of_imgs: sequence of (B, C, H, W, D)
        all = torch.cat(multiple_imgs, dim=0)  # (B_total, C, H, W, D)
        all_emb = self.encode(all)  # (B_total, emb_dim)
        multiple_emb = torch.split(
            all_emb, [imgs.shape[0] for imgs in multiple_imgs], dim=0
        )
        return multiple_emb  # tuple of (B, emb_dim)

    def encode(self, imgs):
        """
        use this for all modalities
        """
        # imgs: (B, C, H, W, D)
        emb = self.encoder(imgs)  # (B, emb_dim)
        if self.normalize_embeddings:
            emb = emb / torch.linalg.vector_norm(emb, dim=-1, keepdim=True)
        return emb

    def discriminate(self, a, b):
        # a, b: (B, emb_dim)
        x = torch.cat([a, b], dim=-1)  # (B, emb_dim * 2)
        return self.disc_head(x)  # (B, 1) probabilities

    def forward(self, x):
        raise NotImplementedError("Use encode() and discriminate()")
