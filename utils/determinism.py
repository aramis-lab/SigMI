import logging
import os
import random

import numpy as np
import torch
from torch.utils.data import get_worker_info


logger = logging.getLogger(__name__)


def seed_everything(cfg) -> None:
    """
    seed process-level rngs and deterministic backend settings.
    call this once at the start of each train or eval entry point.
    """
    seed = int(cfg.seed)

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = cfg.determinism.cublas_workspace_config

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = cfg.determinism.cudnn_benchmark
    torch.backends.cudnn.deterministic = cfg.determinism.cudnn_deterministic
    torch.use_deterministic_algorithms(
        cfg.determinism.torch_deterministic_algorithms,
        warn_only=cfg.determinism.torch_deterministic_warn_only,
    )

    logger.info(f"Seeded process rngs with seed={seed}")


def make_torch_generator(seed: int, offset: int = 0) -> torch.Generator:
    """
    create a named generator for samplers and dataloader worker base seeds.
    offsets let train, val, and eval streams stay independent.
    """
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(offset))
    return generator


def make_worker_init_fn():
    """
    create a worker init function that seeds python, numpy, torch, and monai transforms.
    dataloader gives each worker a deterministic torch.initial_seed from its generator.
    """
    return _seed_worker


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

    worker_info = get_worker_info()
    assert worker_info is not None, "worker init must run inside a dataloader worker"
    seed_dataset_transforms(worker_info.dataset, seed=worker_seed)

    logger.info(
        f"Seeded dataloader worker_id={worker_id} with seed={worker_seed}"
    )


def seed_dataset_transforms(dataset, seed: int) -> None:
    """
    seed randomizable transforms attached to dataset wrappers.
    this covers all transforms attached to dataset wrappers.
    """
    for transform in _iter_dataset_transforms(dataset):
        seed_transform(transform, seed=seed)


def seed_transform(transform, seed: int) -> None:
    """
    seed one monai-style transform or compose.
    compose forwards the seed to its randomizable children.
    """
    if transform is None:
        return
    if hasattr(transform, "set_random_state"):
        transform.set_random_state(seed=seed)


def _iter_dataset_transforms(dataset):
    for attr in (
        "transform",
        "pre_transform",
        "batch_transform",
        "post_transform",
    ):
        if hasattr(dataset, attr):
            yield getattr(dataset, attr)

    for attr in ("dataset", "base_dataset"):
        if hasattr(dataset, attr):
            yield from _iter_dataset_transforms(getattr(dataset, attr))
