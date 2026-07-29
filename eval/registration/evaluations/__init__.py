from eval.registration import lumir_learn2reg_2025
from eval.registration.evaluations import landmark_tre


_IMPLEMENTATIONS = {
    "landmark_tre": (
        landmark_tre.evaluate,
        landmark_tre.aggregate,
    ),
    "lumir_learn2reg_2025": (
        lumir_learn2reg_2025.evaluate,
        lumir_learn2reg_2025.aggregate,
    ),
}


def evaluate_registration(evaluation_format, sample, displacement):
    """run the selected annotation-specific registration evaluation."""
    assert evaluation_format in _IMPLEMENTATIONS, (
        f"unsupported registration evaluation format: {evaluation_format}"
    )
    evaluate, _ = _IMPLEMENTATIONS[evaluation_format]
    return evaluate(sample, displacement)


def aggregate_registration_metrics(evaluation_format, rows):
    """aggregate metrics using the selected evaluation implementation."""
    assert evaluation_format in _IMPLEMENTATIONS, (
        f"unsupported registration evaluation format: {evaluation_format}"
    )
    _, aggregate = _IMPLEMENTATIONS[evaluation_format]
    return aggregate(rows)
