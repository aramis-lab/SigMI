import numpy as np

from eval.registration.evaluations import (
    curious2018,
    landmark_tre,
    learn2reg_abdomen_mrct_2021,
    lumir_learn2reg_2025,
    remind2reg_2025,
    trusted,
)


_IMPLEMENTATIONS = {
    "trusted": (
        trusted.evaluate,
        trusted.aggregate,
        trusted.REQUIRED_SAMPLE_KEYS,
        trusted.CURVE_METRIC,
    ),
    "curious2018": (
        curious2018.evaluate,
        curious2018.aggregate,
        curious2018.REQUIRED_SAMPLE_KEYS,
        curious2018.CURVE_METRIC,
    ),
    "landmark_tre": (
        landmark_tre.evaluate,
        landmark_tre.aggregate,
        landmark_tre.REQUIRED_SAMPLE_KEYS,
        landmark_tre.CURVE_METRIC,
    ),
    "lumir_learn2reg_2025": (
        lumir_learn2reg_2025.evaluate,
        lumir_learn2reg_2025.aggregate,
        lumir_learn2reg_2025.REQUIRED_SAMPLE_KEYS,
        lumir_learn2reg_2025.CURVE_METRIC,
    ),
    "learn2reg_abdomen_mrct_2021": (
        learn2reg_abdomen_mrct_2021.evaluate,
        learn2reg_abdomen_mrct_2021.aggregate,
        learn2reg_abdomen_mrct_2021.REQUIRED_SAMPLE_KEYS,
        learn2reg_abdomen_mrct_2021.CURVE_METRIC,
    ),
    "remind2reg_2025": (
        remind2reg_2025.evaluate,
        remind2reg_2025.aggregate,
        remind2reg_2025.REQUIRED_SAMPLE_KEYS,
        remind2reg_2025.CURVE_METRIC,
    ),
}


def evaluate_registration(evaluation_format, sample, displacement):
    """run the selected annotation-specific registration evaluation."""
    assert evaluation_format in _IMPLEMENTATIONS, (
        f"unsupported registration evaluation format: {evaluation_format}"
    )
    evaluate, _, _, _ = _IMPLEMENTATIONS[evaluation_format]
    return evaluate(sample, displacement)


def aggregate_registration_metrics(evaluation_format, rows):
    """aggregate metrics using the selected evaluation implementation."""
    assert evaluation_format in _IMPLEMENTATIONS, (
        f"unsupported registration evaluation format: {evaluation_format}"
    )
    _, aggregate, _, _ = _IMPLEMENTATIONS[evaluation_format]
    return aggregate(rows)


def aggregate_identity_metric(evaluation_format, rows):
    """summarize zero-field scores across the evaluated cases.
    keep this separate from each dataset's native initial metrics."""
    metric_name = f"identity_{registration_curve_metric(evaluation_format)}"
    values = [row[metric_name] for row in rows]
    return {
        f"{metric_name}_mean": float(np.mean(values)),
        f"{metric_name}_std": float(np.std(values)),
    }


def missing_registration_annotations(evaluation_format, sample):
    """list annotations required by this evaluation but absent from a sample."""
    assert evaluation_format in _IMPLEMENTATIONS, (
        f"unsupported registration evaluation format: {evaluation_format}"
    )
    _, _, required_sample_keys, _ = _IMPLEMENTATIONS[evaluation_format]
    return [
        key for key in required_sample_keys
        if key not in sample
    ]


def registration_curve_metric(evaluation_format):
    """return the primary per-step quality metric for an evaluation protocol."""
    assert evaluation_format in _IMPLEMENTATIONS, (
        f"unsupported registration evaluation format: {evaluation_format}"
    )
    _, _, _, curve_metric = _IMPLEMENTATIONS[evaluation_format]
    return curve_metric
