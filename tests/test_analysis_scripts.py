import pandas as pd

from utils.scripts.analyze_multi import _analyze_runs, _best_rows, _summary_rows
from utils.scripts.analyze_registration import (
    _normalize_registration_config,
    _normalize_registration_overrides,
    _sample_stats,
    _summary_metrics,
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
