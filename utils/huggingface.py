from discriminator.fully_convolutional import FullyConvolutional3DSigLIP


def discriminator_from_hf(hf_model):
    """copy a hugging face sigmi model into the codebase discriminator.

    the hub model keeps the discriminator's state dict, so weights are loaded unchanged.
    """
    config = hf_model.config
    discriminator = FullyConvolutional3DSigLIP(
        embedding_dim=config.embedding_dim,
        n_negatives_per_positive=config.training_batch_size - 1,
        siglip_temp_init=hf_model.temperature.item(),
        siglip_temp_learnable=False,
        siglip_bias_init=hf_model.bias.item(),
        siglip_bias_learnable=False,
        blocks_per_stage=config.blocks_per_stage,
        stage_channels=config.stage_channels,
        kernel_sizes=config.kernel_sizes,
        pointwise_second_block=config.pointwise_second_block,
    )
    discriminator.load_state_dict(hf_model.state_dict(), strict=True)
    assert discriminator.receptive_field == hf_model.receptive_field
    return discriminator
