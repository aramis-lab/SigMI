from discriminator.model import Discriminator


def discriminator_gradient_norms(discriminator: Discriminator):
    total = 0.0
    encoder = 0.0
    disc_head = 0.0
    for name, param in discriminator.named_parameters():
        if param.grad is not None:
            squared_norm = param.grad.data.norm(2).item() ** 2
            total += squared_norm
            if "encoder" in name:
                encoder += squared_norm
            elif "disc_head" in name:
                disc_head += squared_norm

    return {
        "encoder_grad_norm": encoder**0.5,
        "disc_head_grad_norm": disc_head**0.5,
        "total_grad_norm": total**0.5,
    }
