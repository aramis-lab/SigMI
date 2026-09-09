from omegaconf import OmegaConf

from utils.scripts.materialize_registration_hpo_test_config import (
    materialize_test_config,
)


def test_materializes_selected_hpo_values_as_test_config(tmp_path):
    template_path = tmp_path / "config.yaml"
    selected_path = tmp_path / "selected_overrides.yaml"
    output_path = tmp_path / "test_config.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "run": {"name": "hpo", "id": "hpo"},
                "eval": {
                    "split": "val",
                    "registration": {
                        "data": {
                            "metadata": {
                                "filename": "dataset_metadata_fold_0.json"
                            }
                        },
                        "dataset": {
                            "use_masks": True,
                            "split": "val",
                            "n_samples": None,
                            "sample_ids": None,
                        },
                        "solver": {
                            "lambda_weight": 1.0,
                            "grid_spacing": 1,
                        },
                        "visualization": {"max_samples": 5},
                    },
                },
            }
        ),
        template_path,
    )
    OmegaConf.save(
        OmegaConf.create(
            {
                "selected_trial": 7,
                "overrides": {
                    "eval.registration.solver.lambda_weight": (
                        0.11757480092456749
                    ),
                    "eval.registration.solver.grid_spacing": 2,
                    "eval.registration.dataset.use_masks": False,
                },
            }
        ),
        selected_path,
    )

    materialize_test_config(
        template_path=template_path,
        selected_overrides_path=selected_path,
        output_path=output_path,
        run_name="registration_test_fold0_hpo_best_lumir_convex_adam_anatomix",
        run_id=(
            "20260818_registration_test_fold0_hpo_best_"
            "lumir_convex_adam_anatomix"
        ),
    )

    assert output_path.read_text().startswith("# @package _global_\n\n")
    config = OmegaConf.load(output_path)
    assert config.run.name == (
        "registration_test_fold0_hpo_best_lumir_convex_adam_anatomix"
    )
    assert config.run.id == (
        "20260818_registration_test_fold0_hpo_best_"
        "lumir_convex_adam_anatomix"
    )
    assert config.eval.split == "test"
    assert config.eval.registration.dataset.split == "test"
    assert config.eval.registration.dataset.n_samples is None
    assert config.eval.registration.dataset.sample_ids is None
    assert config.eval.registration.visualization.max_samples == 0
    assert config.eval.registration.solver.lambda_weight == (
        0.11757480092456749
    )
    assert config.eval.registration.solver.grid_spacing == 2
    assert config.eval.registration.dataset.use_masks is False
