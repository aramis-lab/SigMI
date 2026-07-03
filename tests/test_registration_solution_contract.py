from eval.registration.evaluator import _validate_history


def test_validate_history_accepts_step_loss_rows():
    _validate_history([{"step": 0, "loss": 1.0}])


def test_validate_history_rejects_missing_loss():
    try:
        _validate_history([{"step": 0}])
    except AssertionError:
        return
    raise AssertionError("history rows without loss should fail")
