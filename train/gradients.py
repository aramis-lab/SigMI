from discriminator.fully_convolutional import FullyConvolutional3DSigLIP


def discriminator_gradient_norms(discriminator: FullyConvolutional3DSigLIP):
    total = 0.0
    encoder = 0.0
    siglip = 0.0
    for name, param in discriminator.named_parameters():
        if param.grad is not None:
            squared_norm = param.grad.data.norm(2).item() ** 2
            total += squared_norm
            if name in ["siglip_log_temp", "siglip_bias"]:
                siglip += squared_norm
            else:
                encoder += squared_norm

    return {
        "encoder_grad_norm": encoder**0.5,
        "siglip_grad_norm": siglip**0.5,
        "total_grad_norm": total**0.5,
    }
