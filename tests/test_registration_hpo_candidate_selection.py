from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eval.registration.hpo import candidate_selection as selection


@pytest.mark.parametrize('collapsed', [(), ('box-cox',), ('box-cox', 'yeo-johnson')])
def test_objective_transform_fallback_and_inverse(monkeypatch, collapsed):
    calls = []
    original = selection.PowerTransformer

    class Transformer:
        def __init__(self, method):
            self.method = method
            self.transformer = original(method=method)

        def fit_transform(self, values):
            calls.append(self.method)
            if self.method in collapsed:
                return np.zeros_like(values)
            return self.transformer.fit_transform(values)

        def inverse_transform(self, values):
            return self.transformer.inverse_transform(values)

    monkeypatch.setattr(selection, 'PowerTransformer', Transformer)
    objectives = np.array([[1.], [2.], [4.], [8.]])
    transformed, inverse = selection._transform_objectives(objectives)
    torch.testing.assert_close(inverse(transformed).double(), torch.tensor(objectives, dtype=torch.float64))
    assert calls == (['box-cox'] if not collapsed else ['box-cox', 'yeo-johnson'])
    if len(collapsed) == 2:
        torch.testing.assert_close(transformed, torch.tensor(objectives, dtype=torch.float32))


def test_extreme_box_cox_inverse_uses_double_precision():
    objectives = np.linspace(4.6, 5., 45).tolist() + [5.5, 5.6, 5.9, 6., 7.1]
    objectives = np.asarray(objectives).reshape(-1, 1)
    transformed, inverse = selection._transform_objectives(objectives)
    restored = inverse(transformed)
    assert torch.isfinite(restored).all()
    np.testing.assert_allclose(restored.numpy(), objectives, rtol=0.003)


def test_prediction_rows_match_completed_trials(monkeypatch):
    trials = [SimpleNamespace(number=0, params={"x": 3.}),
              SimpleNamespace(number=2, params={"x": 1.}),
              SimpleNamespace(number=3, params={"x": 2.})]
    study = SimpleNamespace(get_trials=lambda **kwargs: trials)
    space = SimpleNamespace(transform=lambda frame: (torch.tensor(frame.values), None))
    sampler = SimpleNamespace(synchronize=lambda study: None,
                              _hebo_parameters=lambda params: params,
                              _hebo=SimpleNamespace(space=space))
    model = SimpleNamespace(predict=lambda x, categorical: (x, None))
    monkeypatch.setattr(selection, "_fit_gp_model", lambda hebo: (model, lambda x: x))
    assert selection.best_posterior_trial_numbers(study, sampler, 2, 2) == [2, 3]
