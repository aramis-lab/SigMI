from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest


CONFIG_DIR = Path(__file__).parents[1] / "config"
SOLVER_SPACE = {
    "adam_grid_spacing": ("int", 1, 2, False),
    "lambda_weight": ("float", 1.0e-2, 2.0, True),
    "grid_spacing": ("int", 2, 6, False),
    "displacement_half_width": ("int", 1, 6, False),
    "deformation_learning_rate": ("float", 1.0e-2, 1.0e1, True),
}
PROFILE_CASES = (
    (
        "lumir_convex_adam_deepmi_structural_rep",
        "convex_adam_deepmi_structural_rep",
        False,
        False,
    ),
    (
        "lumir_convex_adam_deepmi_structural_rep_mind",
        "convex_adam_deepmi_structural_rep_mind",
        True,
        False,
    ),
    (
        "learn2reg_abdomen_mrct_convex_adam_deepmi_structural_rep",
        "convex_adam_deepmi_structural_rep",
        False,
        True,
    ),
    (
        "learn2reg_abdomen_mrct_convex_adam_deepmi_structural_rep_mind",
        "convex_adam_deepmi_structural_rep_mind",
        True,
        True,
    ),
)


def _signature(parameter):
    return (
        str(parameter.distribution),
        parameter.low,
        parameter.high,
        bool(parameter.log),
    )


@pytest.mark.parametrize(
    "profile,study_name,include_mind,searches_masks",
    PROFILE_CASES,
)
def test_structural_rep_hpo_profiles_use_explicit_search_spaces(
    profile,
    study_name,
    include_mind,
    searches_masks,
):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/registration_hpo={profile}",
            ],
        )

    search_space = cfg.eval.registration.hpo.search_space
    actual_solver_space = {
        name: _signature(parameter)
        for name, parameter in search_space.items()
        if parameter.distribution != "categorical"
    }
    assert actual_solver_space == SOLVER_SPACE
    assert cfg.eval.registration.hpo.study_name == study_name
    assert cfg.eval.registration.metric.name == "deepmi_structural_rep"
    assert cfg.eval.registration.metric.inference_dtype == "bfloat16"
    assert bool(cfg.eval.registration.metric.mind.enabled) is include_mind
    assert ("use_masks" in search_space) is searches_masks
    assert "loss_scale" not in search_space
    assert "feature_scale" not in search_space

    if searches_masks:
        assert list(search_space.use_masks.choices) == [False, True]
