from pathlib import Path

from hydra import compose, initialize_config_dir
import torch

from eval.cbr import _compare_blockwise


class MeanProductMetric:
    is_symmetric = True

    def compare(self, first_encodings, second_encodings):
        return (
            first_encodings * second_encodings
        ).flatten(start_dim=1).mean(dim=1)


def test_pairwise_comparison_supports_dense_encoding_volumes():
    metric = MeanProductMetric()
    first_encodings = torch.arange(24, dtype=torch.float32).reshape(
        3,
        2,
        2,
        2,
        1,
    )
    second_encodings = torch.arange(16, dtype=torch.float32).reshape(
        2,
        2,
        2,
        2,
        1,
    )

    scores = _compare_blockwise(
        metric=metric,
        feats_q=first_encodings,
        feats_k=second_encodings,
        device=torch.device("cpu"),
        block_size=2,
        spacing_name="test",
    )
    expected = torch.stack(
        [
            torch.stack(
                [
                    metric.compare(first[None], second[None])[0]
                    for second in second_encodings
                ]
            )
            for first in first_encodings
        ]
    )

    torch.testing.assert_close(scores, expected)


def test_each_downstream_task_owns_its_metric_configuration():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "eval.cbr.metric.stride=4",
            ],
        )

    assert "metric" not in cfg.eval
    assert cfg.eval.registration.metric.name == "ssd"
    assert cfg.eval.cbr.metric.name == "deepmi"
    assert cfg.eval.cbr.metric.stride == 4
    assert cfg.eval.km.metric.name == "deepmi"
    assert cfg.eval.km.metric.stride == 1
    assert cfg.eval.controlled_deformation.metric.name == "deepmi"
    assert cfg.eval.controlled_deformation.metric.stride == 1
