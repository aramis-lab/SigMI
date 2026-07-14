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
        },
        {
            "initial_tre_mean_mm": 14.0,
            "initial_tre_median_mm": 10.0,
            "tre_mean_mm": 7.0,
            "tre_median_mm": 6.0,
            "tre_mean_improvement_mm": 7.0,
            "tre_median_improvement_mm": 4.0,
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
