from functools import partial

import numpy as np
import pandas as pd
from hebo.models.model_factory import get_model
from sklearn.preprocessing import PowerTransformer
import torch
from optuna.trial import TrialState


def _inverse_transform(values, power_transformer, standard_deviation):
    if power_transformer is None:
        return values
    restored = power_transformer.inverse_transform(values.double().numpy(force=True))
    result = torch.from_numpy(restored * standard_deviation)
    assert torch.isfinite(result).all(), "nonfinite inverse-transformed posterior means"
    return result


def _transform_objectives(objectives):
    """use HEBO's power-transform sequence, retaining the matching inverse."""
    standard_deviation = objectives.std()
    assert standard_deviation > 0, "HEBO candidate selection needs varying objectives"
    methods = ("box-cox", "yeo-johnson") if objectives.min() > 0 else ("yeo-johnson",)
    for method in methods:
        # Box-Cox is scale invariant after standardization; center its inputs
        # around one to avoid catastrophic cancellation for extreme exponents.
        scale = np.exp(np.log(objectives).mean()) if method == "box-cox" else standard_deviation
        transformer = PowerTransformer(method=method)
        transformed = torch.as_tensor(
            transformer.fit_transform(objectives / scale),
            dtype=torch.float32,
        )
        if torch.isfinite(transformed).all() and transformed.std() >= 0.5:
            return transformed, partial(
                _inverse_transform,
                power_transformer=transformer,
                standard_deviation=scale,
            )
    return torch.as_tensor(objectives, dtype=torch.float32), partial(
        _inverse_transform, power_transformer=None, standard_deviation=1.0,
    )


def _fit_gp_model(hebo):
    continuous, categorical = hebo.space.transform(hebo.X)
    transformed, inverse_transform = _transform_objectives(hebo.y)
    model = get_model(
        hebo.model_name,
        hebo.space.num_numeric,
        hebo.space.num_categorical,
        1,
        **hebo.model_config,
    )
    model.fit(continuous, categorical, transformed)
    return model, inverse_transform


def best_posterior_trial_numbers(study, sampler, n_candidates, repeats):
    """rank sampled trials by HEBO posterior mean as in the LoCoR study."""
    sampler.synchronize(study)
    completed_trials = study.get_trials(
        deepcopy=False,
        states=(TrialState.COMPLETE,),
    )
    assert len(completed_trials) >= n_candidates
    trial_numbers = [trial.number for trial in completed_trials]
    means = []
    candidate_parameters = pd.DataFrame([
        sampler._hebo_parameters(trial.params) for trial in completed_trials
    ])
    continuous, categorical = sampler._hebo.space.transform(candidate_parameters)
    for _ in range(repeats):
        model, inverse_transform = _fit_gp_model(sampler._hebo)
        posterior_mean, _ = model.predict(continuous, categorical)
        assert torch.isfinite(posterior_mean).all(), "nonfinite GP posterior means"
        means.append(inverse_transform(posterior_mean))
    mean = torch.stack(means, dim=0).mean(dim=0)
    assert torch.isfinite(mean).all(), "nonfinite candidate ranking"
    print(f"Posterior candidate scores: {list(zip(trial_numbers, mean[:, 0].tolist()))}", flush=True)
    best_indices = torch.argsort(mean[:, 0], stable=True)
    return [
        trial_numbers[int(best_indices[index])]
        for index in range(n_candidates)
    ]
