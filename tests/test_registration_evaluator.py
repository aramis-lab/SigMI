import json
from pathlib import Path
from types import SimpleNamespace

from eval.registration import evaluator
from eval.registration.evaluator import _aggregate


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

    results = _aggregate(rows)

    assert results["num_samples"] == 2
    assert results["initial_tre_mean_mm"] == 12.0
    assert results["initial_tre_median_mm"] == 9.0
    assert results["tre_mean_mm"] == 6.5
    assert results["tre_median_mm"] == 5.5
    assert results["tre_mean_improvement_mm"] == 5.5
    assert results["tre_median_improvement_mm"] == 3.5
    assert results["registration_runtime_mean_seconds"] == 3.5
    assert results["registration_runtime_median_seconds"] == 3.5
    assert results["registration_runtime_total_seconds"] == 7.0


class _Dataset:
    def __init__(self, cfg):
        _ = cfg
        self.samples = [
            {
                "sample_id": "sample_0",
                "orig_id": "orig_0",
                "category": "test",
                "transform_type": "deformable",
                "initial_affine": "initial",
            },
            {
                "sample_id": "sample_1",
                "orig_id": "orig_1",
                "category": "test",
                "transform_type": "deformable",
                "initial_affine": "initial",
            },
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class _Solver:
    name = "test_solver"

    def register(self, cfg, metric, sample, sample_dir):
        _ = cfg, metric, sample, sample_dir
        return {
            "affine": "registered",
            "warped_moving": None,
            "history": [{"step": 0, "loss": 1.0}],
            "debug_warped": [],
        }


def test_registration_eval_writes_metrics_and_runtime_for_every_sample(
    tmp_path,
    monkeypatch,
):
    cfg = SimpleNamespace(
        device="cpu",
        local_logging=SimpleNamespace(
            registration=SimpleNamespace(enabled=True, dir="registration")
        ),
        eval=SimpleNamespace(
            registration=SimpleNamespace(
                visualization=SimpleNamespace(max_samples=0)
            )
        ),
    )
    metric = SimpleNamespace(name="test_metric")
    times = iter([10.0, 12.0, 20.0, 25.0])
    monkeypatch.setattr(evaluator, "RegistrationManifestDataset", _Dataset)
    monkeypatch.setattr(evaluator, "build_metric", lambda cfg, model: metric)
    monkeypatch.setattr(evaluator, "build_solver", lambda cfg: _Solver())
    monkeypatch.setattr(evaluator, "perf_counter", lambda: next(times))
    monkeypatch.setattr(
        evaluator,
        "evaluate_solution",
        lambda sample, affine: {
            "tre_mean_mm": 4.0 if affine == "initial" else 2.0,
            "tre_median_mm": 3.0 if affine == "initial" else 1.0,
            "n_landmarks": 1,
        },
    )

    results = evaluator.run_registration_eval(cfg, model=None, output_dir=tmp_path)

    registration_dir = Path(tmp_path) / "registration"
    for sample_id, runtime in (("sample_0", 2.0), ("sample_1", 5.0)):
        metrics_path = registration_dir / "samples" / sample_id / "metrics.json"
        assert metrics_path.exists()
        with metrics_path.open() as f:
            metrics = json.load(f)
        assert metrics["registration_runtime_seconds"] == runtime
    assert results["registration_runtime_mean_seconds"] == 3.5
    assert results["registration_runtime_total_seconds"] == 7.0
