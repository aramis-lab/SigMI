import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from eval.registration import evaluator
from eval.registration.evaluations import aggregate_identity_metric, landmark_tre
from eval.registration.evaluator import _aggregate_runtime


OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def test_standalone_and_training_validation_use_the_dense_sigmi_metric():
    config_dir = Path(__file__).parents[1] / "config"
    eval_metric_cfg = OmegaConf.load(config_dir / "eval/metric/sigmi.yaml")
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        train_cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    training_registration_cfg = train_cfg.train.extensive_validation.registration

    assert OmegaConf.to_container(eval_metric_cfg) == {
        "name": "sigmi",
        "stride": 1,
        "cost_volume": "negative_pmi",
        "inference_dtype": "bfloat16",
        "memory_efficient_stride": 2,
        "checkpoint_dir": "${eval.target.checkpoint_dir}",
        "checkpoint_glob": "${eval.target.checkpoint_glob}",
        "snapshot_dir": "${eval.target.snapshot_dir}",
        "config_path": "${eval.target.hydra_run_dir}/.hydra/config.yaml",
    }
    assert OmegaConf.to_container(training_registration_cfg.metric) == {
        "name": "sigmi",
        "stride": 1,
        "cost_volume": "negative_pmi",
        "inference_dtype": "bfloat16",
        "memory_efficient_stride": 2,
        "checkpoint_dir": "${eval.target.checkpoint_dir}",
        "checkpoint_glob": "${eval.target.checkpoint_glob}",
        "snapshot_dir": "${eval.target.snapshot_dir}",
        "config_path": "${eval.target.hydra_run_dir}/.hydra/config.yaml",
    }


def test_registration_eval_defaults_to_upenn():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    assert cfg.eval.registration.data.name == "upenn-gbm"
    assert cfg.eval.registration.data.registration.output_dir.endswith(
        "/ds/registration/upenn-gbm"
    )
    assert cfg.eval.registration.evaluation.skip_missing_annotations is False
    assert cfg.eval.registration.solver.name == "multires_svf"
    assert "step_indices" not in cfg.eval.registration.visualization
    assert (
        cfg.eval.registration.data.preprocessing.foreground_mask.apply_to_images
        is False
    )


def test_skullstripped_upenn_registration_config_only_enables_foreground_masking():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data=upenn-gbm-skullstripped",
            ],
        )
    OmegaConf.resolve(cfg)

    data_cfg = cfg.eval.registration.data
    gen_cfg = data_cfg.registration
    assert data_cfg.name == "upenn-gbm-skullstripped"
    assert data_cfg.materialization.output_dir.endswith(
        "/ds/materialized/upenn-gbm-skullstripped"
    )
    assert gen_cfg.output_dir.endswith(
        "/ds/registration/upenn-gbm-skullstripped"
    )
    assert data_cfg.preprocessing.foreground_mask.apply_to_images is True
    assert gen_cfg.transform_types == ["rigid", "affine", "deformable"]
    assert gen_cfg.n_samples is None
    assert gen_cfg.n_landmarks == 256
    assert gen_cfg.seed == 7142


def test_registration_aggregate_includes_initial_and_improvement_tre():
    rows = [
        {
            "initial_tre_mean_mm": 10.0,
            "initial_tre_median_mm": 8.0,
            "tre_mean_mm": 6.0,
            "tre_median_mm": 5.0,
            "tre_mean_improvement_mm": 4.0,
            "tre_median_improvement_mm": 3.0,
            "registration_runtime_seconds": 2.0,
        },
        {
            "initial_tre_mean_mm": 14.0,
            "initial_tre_median_mm": 10.0,
            "tre_mean_mm": 7.0,
            "tre_median_mm": 6.0,
            "tre_mean_improvement_mm": 7.0,
            "tre_median_improvement_mm": 4.0,
            "registration_runtime_seconds": 5.0,
        },
    ]

    results = {
        **_aggregate_runtime(rows),
        **landmark_tre.aggregate(rows),
    }

    assert results["num_samples"] == 2
    assert results["initial_tre_mean_mm"] == 12.0
    assert results["initial_tre_median_mm"] == 9.0
    assert results["tre_mean_mm"] == 6.5
    assert results["tre_median_mm"] == 5.5
    assert results["tre_mean_improvement_mm"] == 5.5
    assert results["tre_median_improvement_mm"] == 3.5
    assert results["registration_runtime_mean_seconds"] == 3.5
    assert results["registration_runtime_std_seconds"] == 1.5
    assert results["registration_runtime_median_seconds"] == 3.5
    assert results["registration_runtime_total_seconds"] == 7.0


def test_identity_metric_uses_population_std_for_lumir():
    results = aggregate_identity_metric(
        evaluation_format="lumir_learn2reg_2025",
        rows=[
            {"identity_lumir_public_dice": 0.6},
            {"identity_lumir_public_dice": 0.8},
        ],
    )

    assert results["identity_lumir_public_dice_mean"] == pytest.approx(0.7)
    assert results["identity_lumir_public_dice_std"] == pytest.approx(0.1)


def test_landmark_tre_evaluation_requires_landmarks():
    with pytest.raises(
        AssertionError,
        match="requires reference_landmarks",
    ):
        landmark_tre.evaluate(
            sample={},
            displacement=torch.zeros((3, 2, 2, 2)),
        )


class _Dataset:
    def __init__(self, path, selection_cfg):
        _ = path, selection_cfg
        self.samples = [
            {
                "sample_id": "sample_0",
                "orig_id": "orig_0",
                "category": "test",
                "transform_type": "deformable",
                "fixed": torch.zeros((1, 1, 2, 2, 2)),
                "reference_landmarks": torch.zeros((1, 3)),
                "target_landmarks": torch.zeros((1, 3)),
                "initial_affine": "initial",
            },
            {
                "sample_id": "sample_1",
                "orig_id": "orig_1",
                "category": "test",
                "transform_type": "deformable",
                "fixed": torch.zeros((1, 1, 2, 2, 2)),
                "initial_affine": "initial",
            },
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class _Solver:
    name = "test_solver"

    def register(self, metric, sample, sample_dir):
        _ = metric, sample, sample_dir
        return {
            "affine": "registered",
            "displacement": torch.ones((3, 2, 2, 2)),
            "warped_moving": None,
            "history": [
                {
                    "step": 0,
                    "stage": "test_stage",
                    "stage_step": 0,
                    "loss": None if metric is None else 1.0,
                }
            ],
            "debug_warped": [
                {
                    "step": 0,
                    "warped_moving": torch.zeros((1, 1, 2, 2, 2)),
                    "displacement": torch.ones((3, 2, 2, 2)),
                }
            ],
        }


@pytest.mark.parametrize("standalone", [False, True])
def test_registration_eval_writes_metrics_and_runtime_for_every_sample(
    standalone,
    tmp_path,
    monkeypatch,
):
    registration_cfg = SimpleNamespace(
        metric=None if standalone else SimpleNamespace(name="test_metric"),
        solver=SimpleNamespace(name="ants_syn" if standalone else "multires_svf"),
        visualization=SimpleNamespace(
            max_samples=1,
            slicer=SimpleNamespace(enabled=False),
        ),
        evaluation=SimpleNamespace(
            format="landmark_tre",
            skip_missing_annotations=True,
        ),
        exports=OmegaConf.create(
            {
                "lumir_learn2reg_2025": {
                    "enabled": False,
                    "output_dir": "exports/lumir_learn2reg_2025",
                }
            }
        ),
        dataset=SimpleNamespace(
            synthesize_moving_image=True,
            split="val",
            transform_types=["deformable"],
            n_samples=None,
        ),
    )
    data_cfg = SimpleNamespace()
    metric = SimpleNamespace(name="test_metric")
    model = torch.nn.Linear(1, 1)
    model.train()
    times = iter([10.0, 12.0, 20.0, 25.0])
    monkeypatch.setattr(
        evaluator,
        "RegistrationDataset",
        lambda data_cfg, selection_cfg, seed: _Dataset(
            tmp_path,
            selection_cfg,
        ),
    )
    def build_test_metric(metric_cfg, model):
        assert not standalone, "standalone evaluation must not construct a metric"
        return metric

    monkeypatch.setattr(evaluator, "build_metric", build_test_metric)
    monkeypatch.setattr(
        evaluator,
        "build_solver",
        lambda registration_cfg, device, model: _Solver(),
    )
    monkeypatch.setattr(evaluator, "perf_counter", lambda: next(times))
    evaluated_displacements = []

    def evaluate_metric(evaluation_format, sample, displacement):
        _ = evaluation_format, sample
        evaluated_displacements.append(displacement.clone())
        return {
            "initial_tre_mean_mm": 4.0,
            "initial_tre_median_mm": 3.0,
            "tre_mean_mm": 4.0 if torch.count_nonzero(displacement) == 0 else 2.0,
            "tre_median_mm": 1.0,
            "tre_mean_improvement_mm": 2.0,
            "tre_median_improvement_mm": 2.0,
            "n_landmarks": 1,
        }

    monkeypatch.setattr(evaluator, "evaluate_registration", evaluate_metric)

    def save_marker(path, *args, **kwargs):
        if path.name == "loss_perf_curve.png":
            assert kwargs["curve_metric"] == "tre_mean_mm"
            assert kwargs["debug_metrics"][0]["tre_mean_mm"] == 2.0
        _ = args
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("visualization")

    def save_step_marker(sample_dir, **kwargs):
        _ = kwargs
        save_marker(sample_dir / "optimization_steps" / "step_0000.png")

    monkeypatch.setattr(evaluator, "save_registration_slice", save_marker)
    monkeypatch.setattr(evaluator, "save_loss_curve", save_marker)
    monkeypatch.setattr(evaluator, "save_step_slices", save_step_marker)
    exported_sample_ids = []
    monkeypatch.setattr(
        evaluator,
        "export_registration_solution",
        lambda exports_cfg, artifact_dir, sample, solution: (
            exported_sample_ids.append(sample["sample_id"])
        ),
    )

    results = evaluator.run_registration_eval(
        registration_cfg=registration_cfg,
        data_cfg=data_cfg,
        seed=42,
        device="cpu",
        model=model,
        output_dir=tmp_path / "registration",
    )

    registration_dir = Path(tmp_path) / "registration"
    for sample_id, runtime in (("sample_0", 2.0), ("sample_1", 5.0)):
        metrics_path = registration_dir / "metrics" / f"{sample_id}.json"
        assert metrics_path.exists()
        with metrics_path.open() as f:
            metrics = json.load(f)
        assert metrics["registration_runtime_seconds"] == runtime
        assert metrics["metric"] == (None if standalone else "test_metric")
        assert metrics["final_loss"] == (None if standalone else 1.0)
        assert "mean_original_resolution_patch_count" not in metrics
    assert json.loads(
        (registration_dir / "metrics" / "sample_0.json").read_text()
    )["identity_tre_mean_mm"] == 4.0
    assert [int(torch.count_nonzero(field)) for field in evaluated_displacements] == [
        24, 0, 24,
    ]
    assert json.loads(
        (registration_dir / "metrics" / "sample_0.json").read_text()
    )["local_metrics_computed"] is True
    skipped_metrics = json.loads(
        (registration_dir / "metrics" / "sample_1.json").read_text()
    )
    assert skipped_metrics["local_metrics_computed"] is False
    assert "identity_tre_mean_mm" not in skipped_metrics
    with (registration_dir / "sample_metrics.csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert csv_rows[0]["identity_tre_mean_mm"] == "4.0"
    assert csv_rows[1]["identity_tre_mean_mm"] == ""
    assert skipped_metrics["missing_evaluation_annotations"] == [
        "reference_landmarks",
        "target_landmarks",
    ]
    visualization_dir = registration_dir / "visualizations" / "sample_0"
    assert json.loads((visualization_dir / "metrics.json").read_text()) == json.loads(
        (registration_dir / "metrics" / "sample_0.json").read_text()
    )
    assert (visualization_dir / "registration_slices.png").exists()
    assert (visualization_dir / "loss_perf_curve.png").exists()
    assert (visualization_dir / "optimization_steps" / "step_0000.png").exists()
    step_metrics = json.loads(
        (
            visualization_dir
            / "optimization_steps"
            / "step_0000_metrics.json"
        ).read_text()
    )
    assert step_metrics["stage"] == "test_stage"
    assert step_metrics["stage_step"] == 0
    assert step_metrics["tre_mean_mm"] == 2.0
    assert not (registration_dir / "visualizations" / "sample_1").exists()
    assert not (registration_dir / "samples").exists()
    assert results["registration_runtime_mean_seconds"] == 3.5
    assert results["registration_runtime_std_seconds"] == 1.5
    assert results["registration_runtime_total_seconds"] == 7.0
    assert results["identity_tre_mean_mm_mean"] == 4.0
    assert results["identity_tre_mean_mm_std"] == 0.0
    assert "macro_mean_original_resolution_patch_count" not in results
    assert results["num_local_metric_samples"] == 1
    assert results["num_skipped_local_metric_samples"] == 1
    assert exported_sample_ids == ["sample_0", "sample_1"]
    assert model.training
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_registration_eval_rejects_missing_annotations_by_default():
    with pytest.raises(
        AssertionError,
        match="missing required annotations",
    ):
        evaluator._evaluate_registration_metrics(
            evaluation_cfg=SimpleNamespace(
                format="lumir_learn2reg_2025",
                skip_missing_annotations=False,
            ),
            sample={"sample_id": "missing_labels"},
            displacement=torch.zeros((3, 2, 2, 2)),
        )
