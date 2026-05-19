import logging

import torch
import torch.nn as nn
import monai
from monai.networks.blocks import ResidualUnit
from monai.networks.nets.efficientnet import efficientnet_params

logger = logging.getLogger(__name__)

DENSENET_ENCODERS = {
    "densenet121": monai.networks.nets.DenseNet121,
    "densenet169": monai.networks.nets.DenseNet169,
    "densenet201": monai.networks.nets.DenseNet201,
    "densenet264": monai.networks.nets.DenseNet264,
}

RESNET_ENCODERS = {
    "resnet10": monai.networks.nets.resnet10,
    "resnet18": monai.networks.nets.resnet18,
    "resnet34": monai.networks.nets.resnet34,
    "resnet50": monai.networks.nets.resnet50,
    "resnet101": monai.networks.nets.resnet101,
    "resnet152": monai.networks.nets.resnet152,
    "resnet200": monai.networks.nets.resnet200,
}

SENET_ENCODERS = {
    "seresnet50": monai.networks.nets.SEResNet50,
    "seresnet101": monai.networks.nets.SEResNet101,
    "seresnet152": monai.networks.nets.SEResNet152,
    "seresnext50": monai.networks.nets.SEResNext50,
    "seresnext101": monai.networks.nets.SEResNext101,
    "senet154": monai.networks.nets.SENet154,
}

VIT_PRESETS = {
    "vit_tiny": (192, 768, 12, 3),
    "vit_small": (384, 1536, 12, 6),
    "vit_base": (768, 3072, 12, 12),
}

EFFICIENTNETBN_ENCODERS = {
    model_name.replace("efficientnet-", "efficientnetbn_"): model_name
    for model_name in efficientnet_params
}


class TupleFirst(nn.Module):
    """unwrap monai modules that return an output plus auxiliary state.

    the discriminator only wants the embedding tensor.
    """

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        out = self.module(x)
        return out[0]


def _build_efficientnetbn_encoder(encoder_cfg, in_channels, out_dim):
    """
    use this over monai efficientnetbn frontend to reduce stride a bit.
    otherwise it would downsample too much for small patches
    """
    model_name = EFFICIENTNETBN_ENCODERS[encoder_cfg.type]
    width_coefficient, depth_coefficient, _, dropout_rate, drop_connect_rate = (
        efficientnet_params[model_name]
    )
    return monai.networks.nets.EfficientNet(
        blocks_args_str=encoder_cfg.efficientnetbn.blocks_args_str,
        spatial_dims=3,
        in_channels=in_channels,
        num_classes=out_dim,
        width_coefficient=width_coefficient,
        depth_coefficient=depth_coefficient,
        dropout_rate=dropout_rate,
        image_size=encoder_cfg.efficientnetbn.img_size,
        drop_connect_rate=drop_connect_rate,
    )


def _build_vit_encoder(encoder_cfg, in_channels, out_dim):
    hidden_size, mlp_dim, num_layers, num_heads = VIT_PRESETS[encoder_cfg.type]
    return TupleFirst(
        monai.networks.nets.ViT(
            in_channels=in_channels,
            img_size=encoder_cfg.vit.img_size,
            patch_size=encoder_cfg.vit.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            classification=True,
            num_classes=out_dim,
            dropout_rate=encoder_cfg.vit.dropout,
            spatial_dims=3,
            qkv_bias=encoder_cfg.vit.qkv_bias,
        )
    )


def build_encoder(encoder_cfg, in_channels, out_dim):
    """build the configured 3d monai backbone as an embedding model.

    all returned modules map (b, c, h, w, d) directly to (b, out_dim).
    """
    if encoder_cfg.type in DENSENET_ENCODERS:
        encoder = DENSENET_ENCODERS[encoder_cfg.type](
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_dim,
            pretrained=encoder_cfg.pretrained,
        )
        if encoder_cfg.densenet.no_max_pool:
            encoder.features.pool0 = nn.Identity()
        return encoder

    if encoder_cfg.type in RESNET_ENCODERS:
        return RESNET_ENCODERS[encoder_cfg.type](
            spatial_dims=3,
            n_input_channels=in_channels,
            num_classes=out_dim,
            pretrained=encoder_cfg.pretrained,
        )

    if encoder_cfg.type in EFFICIENTNETBN_ENCODERS:
        return _build_efficientnetbn_encoder(encoder_cfg, in_channels, out_dim)

    if encoder_cfg.type in SENET_ENCODERS:
        return SENET_ENCODERS[encoder_cfg.type](
            spatial_dims=3,
            in_channels=in_channels,
            num_classes=out_dim,
            pretrained=encoder_cfg.pretrained,
        )

    if encoder_cfg.type in VIT_PRESETS:
        return _build_vit_encoder(encoder_cfg, in_channels, out_dim)

    raise ValueError(f"Unsupported encoder type: {encoder_cfg.type}")


def _build_disc_head(emb_dim, mlp_hidden_dims, mlp_dropout):
    assert len(mlp_hidden_dims) > 0, "mlp.hidden_dims must contain at least one dim"

    layers = []
    in_dim = emb_dim * 2
    for hidden_dim in mlp_hidden_dims:
        layers.append(nn.Linear(in_features=in_dim, out_features=hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout(mlp_dropout))
        in_dim = hidden_dim
    layers.append(nn.Linear(in_features=in_dim, out_features=1))
    layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


class ResNetEmbeddingDecoder(nn.Module):
    """decode a single embedding back into the input patch space.

    the only information path is the embedding vector, so this stays useful as
    an auxiliary pressure on the representation instead of an image skip path.
    """

    def __init__(self, emb_dim, out_channels, img_size, base_channels):
        super().__init__()
        assert len(img_size) == 3, "decoder img_size must be 3d"
        assert img_size[0] == img_size[1] == img_size[2], (
            "decoder expects cubic patches"
        )
        assert img_size[0] in [16, 32, 64], "decoder supports patch sizes 16, 32, and 64"

        self.img_size = tuple(img_size)
        n_upsamples = {16: 2, 32: 3, 64: 4}[img_size[0]]
        start_size = 4
        start_channels = max(emb_dim, base_channels * (2 ** (n_upsamples - 1)))

        self.proj = nn.Sequential(
            nn.Linear(emb_dim, start_channels * start_size**3),
            nn.ReLU(inplace=True),
        )
        self.start_channels = start_channels
        self.start_size = start_size

        blocks = []
        in_channels = start_channels
        for _ in range(n_upsamples):
            out_block_channels = max(base_channels, in_channels // 2)
            blocks.append(
                nn.Sequential(
                    nn.ConvTranspose3d(
                        in_channels,
                        out_block_channels,
                        kernel_size=2,
                        stride=2,
                    ),
                    nn.InstanceNorm3d(out_block_channels),
                    nn.ReLU(inplace=True),
                    ResidualUnit(
                        spatial_dims=3,
                        in_channels=out_block_channels,
                        out_channels=out_block_channels,
                        strides=1,
                        subunits=2,
                        act="RELU",
                        norm="INSTANCE",
                    ),
                )
            )
            in_channels = out_block_channels
        self.blocks = nn.Sequential(*blocks)
        self.out = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, emb):
        x = self.proj(emb)
        x = x.view(
            emb.shape[0],
            self.start_channels,
            self.start_size,
            self.start_size,
            self.start_size,
        )
        x = self.blocks(x)
        out = self.out(x)
        assert out.shape[2:] == self.img_size, "decoder output shape must match input"
        return out


def _normalize_embeddings(emb):
    return emb / torch.linalg.vector_norm(emb, dim=-1, keepdim=True)


def _parameter_summary_modules(discriminator):
    modules = {}
    for name in ["encoder", "disc_head", "decoder"]:
        if hasattr(discriminator, name):
            modules[name] = getattr(discriminator, name)
    return modules


def log_model_info(discriminator, patch_size: list):
    total_params = sum(p.numel() for p in discriminator.parameters())
    modules = _parameter_summary_modules(discriminator)
    module_param_text = " | ".join(
        [
            f"{name}={sum(p.numel() for p in module.parameters()):,}"
            for name, module in modules.items()
        ]
    )
    logger.info(f"model params | total={total_params:,} | {module_param_text}")

    pre_pool_shapes = []
    post_pool_shapes = []

    def _pre_hook(module, args):
        pre_pool_shapes.append(tuple(args[0].shape))

    def _post_hook(module, args, output):
        post_pool_shapes.append(tuple(output.shape))

    hooks = []
    for name, top_module in modules.items():
        if "encoder" in name:
            for module in top_module.modules():
                if isinstance(module, nn.AdaptiveAvgPool3d):
                    hooks.append(module.register_forward_pre_hook(_pre_hook))
                    hooks.append(module.register_forward_hook(_post_hook))

    dummy = torch.zeros(1, 1, *patch_size)
    was_training = discriminator.training
    discriminator.eval()
    with torch.no_grad():
        if isinstance(discriminator, PairedChannelDiscriminator):
            out = discriminator.discriminate(dummy, dummy)
        else:
            out = discriminator.encode(dummy)
    discriminator.train(was_training)

    for h in hooks:
        h.remove()

    if pre_pool_shapes:
        logger.info(
            f"encoder dims | pre_pool={list(pre_pool_shapes[-1])} "
            f"| post_pool={list(post_pool_shapes[-1])} | output={list(out.shape)}"
        )
    else:
        logger.info(f"encoder dims | no adaptive pooling | output={list(out.shape)}")


class SharedEmbeddingDiscriminator(nn.Module):
    architecture = "shared_embedding"

    def __init__(self, cfg):
        super().__init__()

        emb_dim = cfg.discriminator.embedding_dim
        mlp_hidden_dims = cfg.discriminator.mlp.hidden_dims
        mlp_dropout = cfg.discriminator.mlp.dropout
        self.normalize_embeddings = cfg.discriminator.normalize_embeddings
        self.decoder_enabled = cfg.discriminator.decoder.enabled
        self.encoder = build_encoder(
            cfg.discriminator.encoder,
            in_channels=1,
            out_dim=emb_dim,
        )
        self.disc_head = _build_disc_head(emb_dim, mlp_hidden_dims, mlp_dropout)
        if self.decoder_enabled:
            self.decoder = ResNetEmbeddingDecoder(
                emb_dim=emb_dim,
                out_channels=1,
                img_size=list(cfg.data.processing.patch_size),
                base_channels=cfg.discriminator.decoder.base_channels,
            )

    def encode_multiple(self, multiple_imgs):
        # list_of_imgs: sequence of (B, C, H, W, D)
        all_imgs = torch.cat(multiple_imgs, dim=0)  # (B_total, C, H, W, D)
        all_emb = self.encode(all_imgs)  # (B_total, emb_dim)
        multiple_emb = torch.split(
            all_emb,
            [imgs.shape[0] for imgs in multiple_imgs],
            dim=0,
        )
        return multiple_emb  # tuple of (B, emb_dim)

    def encode(self, imgs):
        """encode either modality with the same weights."""
        # imgs: (B, C, H, W, D)
        emb = self.encoder(imgs)  # (B, emb_dim)
        if self.normalize_embeddings:
            emb = _normalize_embeddings(emb)
        return emb

    def reconstruct(self, emb):
        assert self.decoder_enabled, "decoder is disabled"
        return self.decoder(emb)

    def discriminate(self, a, b):
        # a, b: (B, emb_dim)
        x = torch.cat([a, b], dim=-1)  # (B, emb_dim * 2)
        return self.disc_head(x)  # (B, 1) probabilities

    def forward(self, x):
        raise NotImplementedError("Use encode() and discriminate()")


class PairedChannelDiscriminator(nn.Module):
    architecture = "paired_channel"

    def __init__(self, cfg):
        super().__init__()
        self.encoder = build_encoder(
            cfg.discriminator.encoder,
            in_channels=2,
            out_dim=1,
        )

    def discriminate(self, c1, c2):
        # c1, c2: (B, 1, H, W, D)
        paired_imgs = torch.cat([c1, c2], dim=1)
        return torch.sigmoid(self.encoder(paired_imgs))

    def forward(self, x):
        raise NotImplementedError("Use discriminate() with paired modality volumes")


DISCRIMINATOR_ARCHITECTURES = {
    "shared_embedding": SharedEmbeddingDiscriminator,
    "paired_channel": PairedChannelDiscriminator,
}


def Discriminator(cfg):
    return DISCRIMINATOR_ARCHITECTURES[cfg.discriminator.architecture](cfg)
