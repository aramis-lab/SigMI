import hydra

from data.dataset import get_dataset


@hydra.main(version_base="1.3", config_path="config", config_name="pipeline")
def main(cfg):
    ds = get_dataset(cfg.data)


if __name__ == "__main__":
    main()
