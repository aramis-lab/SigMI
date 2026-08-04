from pathlib import Path

import pandas as pd

from utils.scripts.analyze_multi import _analyze_runs, _best_rows, _summary_rows
from utils.scripts.analyze_registration import (
    RegistrationRunAnalysis,
    _comparison_table,
    _comparison_metric_columns,
    _normalize_registration_config,
    _normalize_registration_overrides,
    _resolve_config_text,
    _source_label,
    _sample_stats,
    _summary_metrics,
    _visual_sample_metric_text,
)


def test_amr_summarizes_and_compares_registration_tre(tmp_path):
    run_dir = tmp_path / "0_test"
    csv_dir = run_dir / "csv"
    hydra_dir = run_dir / ".hydra"
    csv_dir.mkdir(parents=True)
    hydra_dir.mkdir()
    (hydra_dir / "overrides.yaml").write_text("[]\n")
    (hydra_dir / "config.yaml").write_text("run:\n  name: test\n")
    pd.DataFrame(
        {
            "step": [10, 20],
            "val/auroc": [0.8, 0.9],
            "val/registration_tre_mean_mm": [3.0, 2.0],
        }
    ).to_csv(csv_dir / "metrics.csv", index=False)

    summary_df = pd.DataFrame(_summary_rows(_analyze_runs([run_dir])))
    best_df = _best_rows(summary_df)

    assert summary_df.loc[0, "min_registration_tre_mean_mm"] == 2.0
    assert summary_df.loc[0, "min_registration_tre_mean_mm_step"] == 20
    assert summary_df.loc[0, "last_registration_tre_mean_mm"] == 2.0
    assert "best min registration TRE" in set(best_df["criterion"])


def test_areg_reports_runtime_and_optional_patch_counts():
    summary = {
        "num_samples": 2,
        "tre_mean_mm": 2.0,
        "tre_median_mm": 1.5,
        "registration_runtime_mean_seconds": 4.0,
        "registration_runtime_median_seconds": 3.5,
        "registration_runtime_total_seconds": 8.0,
    }
    sample_metrics = pd.DataFrame(
        {
            "registration_runtime_seconds": [3.0, 5.0],
            "mean_original_resolution_patch_count": [10.0, 14.0],
        }
    )

    metrics = _summary_metrics(summary)
    stats = _sample_stats(sample_metrics)

    assert metrics["registration_runtime_mean_seconds"] == 4.0
    assert stats["registration_runtime_seconds_std"] == 1.0
    assert stats["mean_original_resolution_patch_count_std"] == 2.0


def test_areg_normalizes_pre_data_refactor_registration_schema():
    legacy_prefix = "eval.registration.data.registration_synthetic"
    config = {
        f"{legacy_prefix}.output_dir": "/project/registration_synthetic/upenn/val",
        f"{legacy_prefix}.transform_types": "['deformable']",
        f"{legacy_prefix}.n_samples": None,
    }
    overrides = {f"{legacy_prefix}.n_samples": "10"}

    normalized_config = _normalize_registration_config(config)
    normalized_overrides = _normalize_registration_overrides(overrides)

    assert normalized_config["eval.registration.data.registration.output_dir"] == (
        "/project/registration_synthetic/upenn/val"
    )
    assert normalized_config["eval.registration.dataset.transform_types"] == (
        "['deformable']"
    )
    assert normalized_config["eval.registration.dataset.n_samples"] is None
    assert normalized_overrides == {
        "eval.registration.dataset.n_samples": "10"
    }


def test_areg_accepts_shared_data_registration_schema():
    config = {
        "eval.registration.data.name": "lumir",
        "eval.registration.evaluation.format": "lumir_learn2reg_2025",
        "eval.registration.dataset.n_samples": None,
    }

    normalized_config = _normalize_registration_config(config)

    assert normalized_config == config


def test_areg_resolves_escaped_nested_hydra_interpolations():
    config = {
        "project_root": "/lustre/fswork/projects/rech/yll/uqe36zn/deepmi",
        "eval.target.run_id": "20260804_000429_reg_full_lumir_tuned",
        "eval.target.hydra_multirun_dir": (
            "${project_root}/outputs_multirun/${eval.target.run_id}"
        ),
    }

    resolved = _resolve_config_text(
        "$\\{eval.target.hydra_multirun_dir\\}/0_$\\{eval.target.run_id\\}",
        config,
    )

    assert resolved == (
        "/lustre/fswork/projects/rech/yll/uqe36zn/deepmi/outputs_multirun/"
        "20260804_000429_reg_full_lumir_tuned/"
        "0_20260804_000429_reg_full_lumir_tuned"
    )


def test_areg_compares_lumir_summary_metrics_without_tre():
    analysis = RegistrationRunAnalysis(
        eval_run_dir=None,
        eval_multirun_name="lumir",
        eval_run_name="0_lumir",
        source_run_dir=None,
        source_multirun_name="",
        source_run_name="",
        label="convex_adam",
        status="ok",
        eval_overrides={},
        eval_config={
            "eval.registration.metric.name": "deepmi",
            "eval.registration.solver.name": "convex_adam",
            "eval.registration.evaluation.format": "lumir_learn2reg_2025",
            "eval.registration.data.name": "lumir",
            "eval.registration.dataset.transform_types": "[]",
            "eval.registration.dataset.n_samples": None,
        },
        source_overrides={},
        source_config={},
        summary={
            "num_samples": 3,
            "lumir_public_dice_mean": 0.81,
            "lumir_public_dice_std": 0.04,
            "lumir_public_hd95_voxels_mean": 2.1,
            "lumir_public_hd95_voxels_std": 0.3,
            "lumir_non_diffeomorphic_volume_percent_mean": 0.0,
            "lumir_non_diffeomorphic_volume_percent_std": 0.0,
        },
        sample_metrics=pd.DataFrame(),
    )

    table = _comparison_table([analysis])

    assert "lumir_public_dice_mean" in table
    assert "0.04000" in table
    assert "lumir_public_hd95_voxels_mean" in table
    assert table.index("lumir_public_dice_mean") < table.index(
        "lumir_public_hd95_voxels_mean"
    ) < table.index("num_samples")
    assert _visual_sample_metric_text(analysis, "case_001") == ""


def test_areg_prioritizes_primary_mean_metrics():
    analysis = RegistrationRunAnalysis(
        eval_run_dir=None,
        eval_multirun_name="mixed",
        eval_run_name="0_mixed",
        source_run_dir=None,
        source_multirun_name="",
        source_run_name="",
        label="mixed",
        status="ok",
        eval_overrides={},
        eval_config={},
        source_overrides={},
        source_config={},
        summary={
            "lumir_non_diffeomorphic_volume_percent_mean": 0.1,
            "lumir_public_hd95_voxels_mean": 2.0,
            "lumir_public_dice_mean": 0.8,
            "lumir_public_id_dice_mean": 0.82,
            "lumir_public_multimodal_dice_mean": 0.78,
            "lumir_public_ood_dice_mean": 0.80,
            "initial_tre_mean_mm": 5.0,
            "tre_median_mm": 1.8,
            "tre_mean_mm": 2.0,
        },
        sample_metrics=pd.DataFrame(),
    )

    columns = _comparison_metric_columns([analysis])

    assert columns[:3] == [
        "tre_mean_mm",
        "lumir_public_dice_mean",
        "lumir_public_hd95_voxels_mean",
    ]

    summary_columns = list(_summary_metrics(analysis.summary))
    assert summary_columns[:3] == [
        "tre_mean_mm",
        "lumir_public_dice_mean",
        "lumir_public_hd95_voxels_mean",
    ]
    assert summary_columns.index("lumir_public_hd95_voxels_mean") < (
        summary_columns.index("lumir_non_diffeomorphic_volume_percent_mean")
    )


def test_areg_uses_benchmark_label_for_a_shared_checkpoint():
    label = _source_label(
        source_run_dir=Path("0_20260727_233343_siglip_lowdeformneg"),
        overrides={},
        config={},
        varying_key_names={},
        shared_source_fallback="convex_adam_deepmi",
    )

    assert label == "convex_adam_deepmi"
