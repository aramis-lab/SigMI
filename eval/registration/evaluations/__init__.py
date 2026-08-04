from eval.registration.evaluations import (
    landmark_tre,
    learn2reg_abdomen_mrct_2021,
    lumir_learn2reg_2025,
)


_IMPLEMENTATIONS = {
    "landmark_tre": (
        landmark_tre.evaluate,
        landmark_tre.aggregate,
        landmark_tre.REQUIRED_SAMPLE_KEYS,
    ),
    "lumir_learn2reg_2025": (
        lumir_learn2reg_2025.evaluate,
        lumir_learn2reg_2025.aggregate,
        lumir_learn2reg_2025.REQUIRED_SAMPLE_KEYS,
    ),
    "learn2reg_abdomen_mrct_2021": (
        learn2reg_abdomen_mrct_2021.evaluate,
        learn2reg_abdomen_mrct_2021.aggregate,
        learn2reg_abdomen_mrct_2021.REQUIRED_SAMPLE_KEYS,
    ),
}


def evaluate_registration(evaluation_format, sample, displacement):
    """run the selected annotation-specific registration evaluation."""
    assert evaluation_format in _IMPLEMENTATIONS, (
        f"unsupported registration evaluation format: {evaluation_format}"
    )
    evaluate, _, _ = _IMPLEMENTATIONS[evaluation_format]
    return evaluate(sample, displacement)


def aggregate_registration_metrics(evaluation_format, rows):
    """aggregate metrics using the selected evaluation implementation."""
    assert evaluation_format in _IMPLEMENTATIONS, (
        f"unsupported registration evaluation format: {evaluation_format}"
    )
    _, aggregate, _ = _IMPLEMENTATIONS[evaluation_format]
    return aggregate(rows)


def missing_registration_annotations(evaluation_format, sample):
    """list annotations required by this evaluation but absent from a sample."""
    assert evaluation_format in _IMPLEMENTATIONS, (
        f"unsupported registration evaluation format: {evaluation_format}"
    )
    _, _, required_sample_keys = _IMPLEMENTATIONS[evaluation_format]
    return [
        key for key in required_sample_keys
        if key not in sample
    ]
