import torch

from eval.registration.evaluator import _validate_debug_warped


def test_validate_debug_warped_accepts_step_snapshot_rows():
    _validate_debug_warped(
        [
            {
                "step": 0,
                "warped_moving": torch.zeros(1, 1, 2, 2, 2),
                "displacement": torch.zeros(3, 2, 2, 2),
            }
        ]
    )


def test_validate_debug_warped_rejects_missing_warped_moving():
    try:
        _validate_debug_warped([{"step": 0}])
    except AssertionError:
        return
    raise AssertionError("debug rows without warped_moving should fail")


def test_validate_debug_warped_rejects_missing_displacement():
    try:
        _validate_debug_warped(
            [{"step": 0, "warped_moving": torch.zeros(1, 1, 2, 2, 2)}]
        )
    except AssertionError:
        return
    raise AssertionError("debug rows without displacement should fail")
