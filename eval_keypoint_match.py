import json
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
import torch

from eval.keypoint_match.evaluator import run_keypoint_match

OmegaConf.register_new_resolver('oc.eval', eval, replace=True)


@hydra.main(version_base='1.3', config_path='config', config_name='keypoint_match')
def main(cfg):
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print(json.dumps(run_keypoint_match(cfg.eval.keypoint_match, Path(HydraConfig.get().runtime.output_dir)), indent=2))


if __name__ == '__main__':
    main()
