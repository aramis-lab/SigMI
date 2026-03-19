import hydra

from data.dataset import create_metadata


@hydra.main(version_base="1.3", config_path="config", config_name="pipeline")
def main(cfg):
    ds = create_metadata(data_cfg=cfg.data)


if __name__ == "__main__":
    main()
