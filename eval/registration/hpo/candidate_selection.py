from functools import partial

import numpy as np
from hebo.models.model_factory import get_model
from sklearn.preprocessing import PowerTransformer
import torch
from optuna.trial import TrialState


def _inverse_transform(values, power_transformer, standard_deviation):
    restored = power_transformer.inverse_transform(values.numpy(force=True))
    return values.new_tensor(restored * standard_deviation)


def _fit_gp_model(hebo):
    continuous, categorical = hebo.space.transform(hebo.X)
    standard_deviation = hebo.y.std()
    assert standard_deviation > 0, "HEBO candidate selection needs varying objectives"
    method = "yeo-johnson" if hebo.y.min() <= 0 else "box-cox"
    power_transformer = PowerTransformer(method=method)
    transformed = power_transformer.fit_transform(
        hebo.y / standard_deviation
    )
    transformed = torch.as_tensor(transformed, dtype=torch.float32)
    assert transformed.std() >= 0.5, (
        "HEBO objective power transformation collapsed the candidate variation"
    )
    model = get_model(
        hebo.model_name,
        hebo.space.num_numeric,
        hebo.space.num_categorical,
        1,
        **hebo.model_config,
    )
    model.fit(continuous, categorical, transformed)
    inverse_transform = partial(
        _inverse_transform,
        power_transformer=power_transformer,
        standard_deviation=standard_deviation,
    )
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
    continuous, categorical = sampler._hebo.space.transform(sampler._hebo.X)
    for _ in range(repeats):
        model, inverse_transform = _fit_gp_model(sampler._hebo)
        posterior_mean, _ = model.predict(continuous, categorical)
        means.append(inverse_transform(posterior_mean))
    mean = torch.stack(means, dim=0).mean(dim=0)
    best_indices = torch.argsort(mean[:, 0], stable=True)
    return [
        trial_numbers[int(best_indices[index])]
        for index in range(n_candidates)
    ]
