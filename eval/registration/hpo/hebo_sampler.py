import collections
import logging
from collections.abc import MutableMapping, Sequence
import random
from typing import Any

import numpy as np
import optuna
from hebo.design_space.design_space import DesignSpace
from hebo.optimizers.hebo import HEBO
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.samplers import BaseSampler
from optuna.study import Study
from optuna.study._study_direction import StudyDirection
from optuna.trial import FrozenTrial, TrialState
import pandas as pd
import torch
from torch.quasirandom import SobolEngine


# HEBO imports gpy_wgp, which globally disables INFO and WARNING messages.
# Restore trial progress and failure tracebacks for the registration application.
logging.disable(logging.NOTSET)


# HEBO's pymoo 0.5 stack still uses aliases removed by Python 3.10 and NumPy 1.24.
collections.MutableMapping = MutableMapping
# Keep NumPy scalar/array conversion; Python bool breaks np.testing assertions.
np.bool = np.bool_
np.float = float
np.int = int
np.object = object


def seed_hpo_randomness(seed):
    """seed stochastic proposals and posterior fits independently of evaluations."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class HEBOSampler(BaseSampler):
    """adapt HEBO to a fixed single-objective Optuna search space.

    this is the sequential subset of OptunaHub's HEBO sampler needed by the
    registration study and can restore its state from completed trials.
    """

    def __init__(
        self,
        search_space: dict[str, BaseDistribution],
        seed: int,
    ):
        self.search_space = search_space
        self.seed = seed
        self._hebo = HEBO(self._convert_to_hebo_design_space(search_space))
        self._hebo.sobol = SobolEngine(
            self._hebo.space.num_paras,
            scramble=True,
            seed=seed,
        )
        self._observed_trial_numbers: set[int] = set()

    @staticmethod
    def _convert_to_hebo_design_space(
        search_space: dict[str, BaseDistribution],
    ) -> DesignSpace:
        design_space = []
        for name, distribution in search_space.items():
            parameter: dict[str, Any] = {"name": name}
            if isinstance(distribution, (FloatDistribution, IntDistribution)):
                if not distribution.log and distribution.step is not None:
                    parameter["type"] = "int"
                    n_steps = int(
                        np.round(
                            (distribution.high - distribution.low)
                            / distribution.step
                            + 1
                        )
                    )
                    parameter["lb"] = 0
                    parameter["ub"] = n_steps - 1
                else:
                    parameter["lb"] = distribution.low
                    parameter["ub"] = distribution.high
                    if distribution.log:
                        parameter["type"] = (
                            "pow_int"
                            if isinstance(distribution, IntDistribution)
                            else "pow"
                        )
                    else:
                        assert isinstance(distribution, FloatDistribution)
                        parameter["type"] = "num"
            elif isinstance(distribution, CategoricalDistribution):
                parameter["type"] = "cat"
                parameter["categories"] = distribution.choices
            else:
                raise NotImplementedError(
                    f"unsupported HEBO distribution: {distribution}"
                )
            design_space.append(parameter)
        return DesignSpace().parse(design_space)

    def _hebo_parameters(self, parameters):
        transformed = dict(parameters)
        for name, distribution in self.search_space.items():
            assert name in transformed, f"completed trial is missing parameter={name}"
            if (
                isinstance(distribution, (FloatDistribution, IntDistribution))
                and not distribution.log
                and distribution.step is not None
            ):
                transformed[name] = (
                    transformed[name] - distribution.low
                ) / distribution.step
        return transformed

    def _append_observation(self, trial_number, parameters, objective):
        observation = pd.DataFrame([self._hebo_parameters(parameters)])
        self._hebo.X = pd.concat(
            [self._hebo.X, observation],
            ignore_index=True,
        )
        self._hebo.y = np.vstack(
            [self._hebo.y, np.asarray([[objective]], dtype=float)]
        )
        self._observed_trial_numbers.add(int(trial_number))

    def _observe(self, study, trial_number, parameters, value):
        direction_sign = (
            1.0 if study.direction == StudyDirection.MINIMIZE else -1.0
        )
        self._append_observation(
            trial_number=trial_number,
            parameters=parameters,
            objective=direction_sign * float(value),
        )

    def _observe_failed(self, study, trial):
        completed_trials = [
            completed
            for completed in study.get_trials(
                deepcopy=False,
                states=(TrialState.COMPLETE,),
            )
            if completed.number < trial.number
        ]
        if completed_trials:
            direction_sign = (
                1.0 if study.direction == StudyDirection.MINIMIZE else -1.0
            )
            objectives = np.asarray(
                [
                    direction_sign * float(completed.value)
                    for completed in completed_trials
                ]
            )
            worst = float(objectives.max())
            spread = float(np.ptp(objectives))
            penalty = worst + (
                spread if spread > 0.0 else max(abs(worst), 1.0)
            )
        else:
            penalty = 1.0
        self._append_observation(
            trial_number=trial.number,
            parameters=trial.params,
            objective=penalty,
        )

    def synchronize(self, study):
        """restore backend observations from persistent finished trials."""
        finished_trials = study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE, TrialState.FAIL),
        )
        for trial in finished_trials:
            if trial.number in self._observed_trial_numbers:
                continue
            if trial.state == TrialState.COMPLETE:
                assert trial.value is not None
                self._observe(
                    study=study,
                    trial_number=trial.number,
                    parameters=trial.params,
                    value=trial.value,
                )
            else:
                self._observe_failed(study=study, trial=trial)

    def infer_relative_search_space(self, study, trial):
        return self.search_space

    def sample_relative(self, study, trial, search_space):
        assert search_space == self.search_space
        self.synchronize(study)
        if "hebo_suggestion" in trial.system_attrs:
            return trial.system_attrs["hebo_suggestion"]["parameters"]
        # proposal randomness must not depend on how much evaluation work ran
        # in this process, or whether the previous evaluation was cached.
        proposal_seed = (self.seed + trial.number) % (2**32)
        seed_hpo_randomness(proposal_seed)
        draws = [
            previous.system_attrs["hebo_suggestion"]["sobol_draws"]
            for previous in study.get_trials(deepcopy=False)
            if "hebo_suggestion" in previous.system_attrs
        ]
        self._hebo.sobol.reset()
        if draws:
            self._hebo.sobol.fast_forward(max(draws))
        parameters = {}
        suggestion = self._hebo.suggest()
        for name, row in suggestion.items():
            distribution = search_space[name]
            value = row.iloc[0]
            if (
                isinstance(distribution, (FloatDistribution, IntDistribution))
                and not distribution.log
                and distribution.step is not None
            ):
                value = distribution.low + value * distribution.step
            if isinstance(value, np.generic):
                value = value.item()
            parameters[name] = value
        # commit the whole proposal before Optuna stores individual parameters.
        # this also makes interruption halfway through parameter sampling safe.
        study._storage.set_trial_system_attr(
            trial._trial_id,
            "hebo_suggestion",
            {"parameters": parameters, "sobol_draws": self._hebo.sobol.num_generated},
        )
        return parameters

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        raise AssertionError(
            f"HEBO search parameter was sampled independently: {param_name}"
        )

    def after_trial(
        self,
        study: Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        if state == TrialState.COMPLETE:
            assert values is not None and len(values) == 1
            self._observe(
                study=study,
                trial_number=trial.number,
                parameters=trial.params,
                value=values[0],
            )
        elif state == TrialState.FAIL:
            self._observe_failed(study=study, trial=trial)
