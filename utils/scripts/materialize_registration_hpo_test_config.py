import argparse
from pathlib import Path

from omegaconf import OmegaConf


def materialize_test_config(
    template_path: Path,
    selected_overrides_path: Path,
    output_path: Path,
    run_name: str,
    run_id: str,
) -> None:
    """turn one completed HPO selection into a normal test config."""
    config = OmegaConf.load(template_path)
    selection = OmegaConf.load(selected_overrides_path)

    assert config.eval.registration.dataset.split == "val"
    assert config.eval.registration.data.metadata.filename == (
        "dataset_metadata_fold_0.json"
    )
    assert len(selection.overrides) > 0

    for path, value in selection.overrides.items():
        OmegaConf.update(config, path, value, merge=False)

    config.run.name = run_name
    config.run.id = run_id
    config.eval.split = "test"
    config.eval.registration.dataset.split = "test"
    config.eval.registration.dataset.n_samples = None
    config.eval.registration.dataset.sample_ids = None
    config.eval.registration.visualization.max_samples = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output_path)
    output_path.write_text(
        f"# @package _global_\n\n{output_path.read_text()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="materialize a test config from an HPO config and selection"
    )
    parser.add_argument("template", type=Path)
    parser.add_argument("selected_overrides", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    materialize_test_config(
        template_path=args.template,
        selected_overrides_path=args.selected_overrides,
        output_path=args.output,
        run_name=args.run_name,
        run_id=args.run_id,
    )


if __name__ == "__main__":
    main()
