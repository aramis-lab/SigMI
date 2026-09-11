import importlib.util
import sys
from contextlib import contextmanager

import torch
from omegaconf import OmegaConf


@contextmanager
def _pyfile_as_module(pyfile_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, pyfile_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    try:
        yield module
    finally:
        sys.modules.pop(module_name, None)


def load_discriminator_from_snapshot(snapshot_path, checkpoint_path, config_path):
    """
    instantiate discriminator object using code snapshot from a training run
    """
    cfg = OmegaConf.load(config_path)

    with _pyfile_as_module(
        pyfile_path=snapshot_path / "discriminator" / "fully_convolutional.py",
        module_name="snapshot_discriminator",
    ) as discriminator_module:
        discriminator = discriminator_module.FullyConvolutional3DSigLIP(
            embedding_dim=cfg.discriminator.embedding_dim,
            n_negatives_per_positive=(
                discriminator_module.infer_negatives_per_positive(cfg)
            ),
            siglip_temp_init=cfg.discriminator.siglip_temp.init,
            siglip_temp_learnable=cfg.discriminator.siglip_temp.learnable,
            siglip_bias_init=cfg.discriminator.siglip_bias.init,
            siglip_bias_learnable=cfg.discriminator.siglip_bias.learnable,
            # Archived snapshots before configurable architectures omit the architecture keys.
            **{
                key: cfg.discriminator[key]
                for key in ("blocks_per_stage", "stage_channels", "kernel_sizes", "pointwise_second_block")
                if key in cfg.discriminator
            },
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = checkpoint["state_dict"]
    discriminator_state_dict = {
        key[len("discriminator.") :]: value
        for key, value in state_dict.items()
        if key.startswith("discriminator.")
    }
    discriminator.load_state_dict(discriminator_state_dict)

    return discriminator
