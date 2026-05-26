import pytest
import torch
from omegaconf import OmegaConf

from discriminator.model import (
    CosineSimilarityDiscriminator,
    DENSENET_ENCODERS,
    EFFICIENTNETBN_ENCODERS,
    RESNET_ENCODERS,
    SENET_ENCODERS,
    VIT_PRESETS,
    Discriminator,
    PairedChannelDiscriminator,
    ResNetEmbeddingDecoder,
    SharedEmbeddingDiscriminator,
    log_model_info,
)


def _cfg(
    encoder_type,
    img_size,
    architecture="shared_embedding",
    mlp_hidden_dims=None,
    decoder_enabled=False,
):
    if mlp_hidden_dims is None:
        mlp_hidden_dims = [13, 13]

    return OmegaConf.create(
        {
            "data": {
                "processing": {
                    "patch_size": [img_size, img_size, img_size],
                },
            },
            "discriminator": {
                "architecture": architecture,
                "embedding_dim": 13,
                "normalize_embeddings": False,
                "mlp": {
                    "dropout": 0.0,
                    "hidden_dims": mlp_hidden_dims,
                },
                "decoder": {
                    "enabled": decoder_enabled,
                    "base_channels": 4,
                },
                "encoder": {
                    "type": encoder_type,
                    "pretrained": False,
                    "densenet": {
                        "no_max_pool": img_size == 16,
                    },
                    "efficientnetbn": {
                        "img_size": img_size,
                        "blocks_args_str": [
                            "r1_k3_s11_e1_i32_o16_se0.25",
                            "r2_k3_s11_e6_i16_o24_se0.25",
                            "r2_k5_s11_e6_i24_o40_se0.25",
                            "r3_k3_s22_e6_i40_o80_se0.25",
                            "r3_k5_s11_e6_i80_o112_se0.25",
                            "r4_k5_s11_e6_i112_o192_se0.25",
                            "r1_k3_s11_e6_i192_o320_se0.25",
                        ],
                    },
                    "vit": {
                        "img_size": img_size,
                        "patch_size": 8,
                        "dropout": 0.0,
                        "qkv_bias": False,
                    },
                },
            }
        }
    )


@pytest.mark.parametrize("img_size", [16, 32, 64])
@pytest.mark.parametrize(
    "encoder_type",
    ["densenet121", "resnet10", "efficientnetbn_b0", "seresnet50", "vit_tiny"],
)
def test_encoder_backbone_outputs_embedding_dim(encoder_type, img_size):
    torch.set_num_threads(1)
    model = Discriminator(_cfg(encoder_type, img_size)).eval()
    imgs = torch.randn(1, 1, img_size, img_size, img_size)

    with torch.no_grad():
        emb = model.encode(imgs)

    assert emb.shape == (1, 13)


@pytest.mark.parametrize(
    ("architecture", "expected_class"),
    [
        ("cosine_similarity", CosineSimilarityDiscriminator),
        ("shared_embedding", SharedEmbeddingDiscriminator),
        ("paired_channel", PairedChannelDiscriminator),
    ],
)
def test_discriminator_factory_selects_architecture(architecture, expected_class):
    model = Discriminator(_cfg("densenet121", 16, architecture=architecture))

    assert isinstance(model, expected_class)


def test_paired_channel_discriminator_scores_image_pairs_directly():
    model = Discriminator(_cfg("densenet121", 16, architecture="paired_channel")).eval()
    c1 = torch.randn(2, 1, 16, 16, 16)
    c2 = torch.randn(2, 1, 16, 16, 16)

    with torch.no_grad():
        pred = model.discriminate(c1, c2)

    assert not hasattr(model, "encode")
    assert not hasattr(model, "encode_multiple")
    assert pred.shape == (2, 1)


def test_cosine_similarity_discriminator_maps_cosine_to_probability_range():
    model = Discriminator(
        _cfg("densenet121", 16, architecture="cosine_similarity")
    ).eval()
    a = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    b = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    pred = model.discriminate(a, b)

    assert not hasattr(model, "disc_head")
    torch.testing.assert_close(
        pred,
        torch.tensor([[1.0], [0.0], [0.5]]),
    )


def test_shared_embedding_disc_head_uses_configured_hidden_dims():
    model = Discriminator(
        _cfg("densenet121", 16, mlp_hidden_dims=[17, 7, 3])
    ).eval()

    linear_layers = [
        module for module in model.disc_head if isinstance(module, torch.nn.Linear)
    ]

    assert [layer.in_features for layer in linear_layers] == [26, 17, 7, 3]
    assert [layer.out_features for layer in linear_layers] == [17, 7, 3, 1]


@pytest.mark.parametrize("img_size", [16, 32, 64])
def test_resnet_embedding_decoder_outputs_input_patch_shape(img_size):
    torch.set_num_threads(1)
    decoder = ResNetEmbeddingDecoder(
        emb_dim=13,
        out_channels=1,
        img_size=[img_size, img_size, img_size],
        base_channels=4,
    ).eval()
    emb = torch.randn(2, 13)

    with torch.no_grad():
        reconstruction = decoder(emb)

    assert reconstruction.shape == (2, 1, img_size, img_size, img_size)


@pytest.mark.parametrize("img_size", [16, 32, 64])
def test_shared_embedding_decoder_reconstructs_current_patch_size(img_size):
    torch.set_num_threads(1)
    model = Discriminator(
        _cfg("densenet121", img_size, decoder_enabled=True)
    ).eval()
    imgs = torch.randn(2, 1, img_size, img_size, img_size)

    with torch.no_grad():
        emb = model.encode(imgs)
        reconstruction = model.reconstruct(emb)

    assert reconstruction.shape == imgs.shape


@pytest.mark.parametrize("decoder_enabled", [False, True])
def test_shared_embedding_decoder_is_configured_explicitly(decoder_enabled):
    model = Discriminator(
        _cfg("densenet121", 16, decoder_enabled=decoder_enabled)
    )

    assert hasattr(model, "decoder") == decoder_enabled
    assert model.decoder_enabled == decoder_enabled


def test_decoder_expands_from_embedding_bottleneck():
    decoder = ResNetEmbeddingDecoder(
        emb_dim=13,
        out_channels=1,
        img_size=[16, 16, 16],
        base_channels=4,
    )

    assert decoder.start_channels >= 13


def test_model_info_dumps_shape_summaries_with_input_sources(tmp_path):
    torch.set_num_threads(1)
    model = Discriminator(
        _cfg("densenet121", 16, decoder_enabled=True)
    ).eval()

    log_model_info(
        discriminator=model,
        patch_size=[16, 16, 16],
        output_dir=tmp_path,
    )

    summary_dir = tmp_path / "model_architecture"
    encoder_summary = (summary_dir / "encoder.txt").read_text()
    decoder_summary = (summary_dir / "decoder.txt").read_text()
    disc_head_summary = (summary_dir / "disc_head.txt").read_text()

    assert "encoder summary" in encoder_summary
    assert "decoder summary" in decoder_summary
    assert "disc_head summary" in disc_head_summary
    assert "input sources" in decoder_summary
    assert "module_input" in decoder_summary
    assert "[1, 13]" in decoder_summary


def test_all_configured_encoder_variants_are_exposed():
    encoder_types = (
        set(DENSENET_ENCODERS)
        | set(RESNET_ENCODERS)
        | set(EFFICIENTNETBN_ENCODERS)
        | set(SENET_ENCODERS)
        | set(VIT_PRESETS)
    )

    assert encoder_types == {
        "densenet121",
        "densenet169",
        "densenet201",
        "densenet264",
        "resnet10",
        "resnet18",
        "resnet34",
        "resnet50",
        "resnet101",
        "resnet152",
        "resnet200",
        "efficientnetbn_b0",
        "efficientnetbn_b1",
        "efficientnetbn_b2",
        "efficientnetbn_b3",
        "efficientnetbn_b4",
        "efficientnetbn_b5",
        "efficientnetbn_b6",
        "efficientnetbn_b7",
        "efficientnetbn_b8",
        "efficientnetbn_l2",
        "seresnet50",
        "seresnet101",
        "seresnet152",
        "seresnext50",
        "seresnext101",
        "senet154",
        "vit_tiny",
        "vit_small",
        "vit_base",
    }
