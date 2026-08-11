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
        pyfile_path=snapshot_path / "discriminator" / "model.py",
        module_name="snapshot_discriminator",
    ) as discriminator_module:
        discriminator = discriminator_module.Discriminator(cfg)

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
