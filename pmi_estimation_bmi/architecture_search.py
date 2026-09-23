"""small architecture comparisons with BMI's fixed optimizer, loss and stopping.

Development uses BMI's held-out split; confirmation uses fresh seeds and a
separate evaluation stream. No integration/reference sweeps run during tuning.
"""

import hashlib
import json
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from pmi_estimation_bmi.critics import make_critic, parameter_count
from pmi_estimation_bmi.evaluation import evaluate, errors
from pmi_estimation_bmi.run import initialize_output, prepare_data, train_model, write_json
from pmi_estimation_bmi.tasks import OracleTask, sample_key


class Tower(eqx.Module):
    layers: tuple
    activation: str = eqx.field(static=True)

    def __init__(self, key, dim, hidden, output, activation):
        self.activation = activation
        assert activation in ("relu", "tanh")
        dimensions = [dim, *hidden, output]
        keys = jax.random.split(key, len(dimensions) - 1)
        self.layers = tuple(eqx.nn.Linear(a, b, key=k)
                            for a, b, k in zip(dimensions[:-1], dimensions[1:], keys))

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jax.nn.relu(layer(x)) if self.activation == "relu" else jnp.tanh(layer(x))
        return self.layers[-1](x)


class CandidateCritic(eqx.Module):
    encoder_x: Tower
    encoder_y: Tower
    normalize: bool = eqx.field(static=True)
    output_activation: str = eqx.field(static=True)
    score_scale: float = eqx.field(static=True)

    def __init__(self, key, dx, dy, cfg):
        kx, ky = jax.random.split(key)
        self.encoder_x = Tower(kx, dx, list(cfg.hidden), cfg.output, cfg.hidden_activation)
        self.encoder_y = Tower(ky, dy, list(cfg.hidden), cfg.output, cfg.hidden_activation)
        self.normalize = cfg.normalize
        self.output_activation = cfg.output_activation
        self.score_scale = cfg.score_scale
        assert self.output_activation in ('identity', 'tanh')

    def __call__(self, x, y):
        x, y = self.encoder_x(x), self.encoder_y(y)
        if self.output_activation == 'tanh':
            x, y = jnp.tanh(x), jnp.tanh(y)
        if self.normalize:
            x, y = x / jnp.linalg.norm(x), y / jnp.linalg.norm(y)
        return self.score_scale * jnp.dot(x, y)



class LearnedScaleCritic(CandidateCritic):
    """our positive learned scale, using the same log parameterization as SigMI."""
    log_temperature: jax.Array

    def __init__(self, key, dx, dy, cfg):
        super().__init__(key, dx, dy, cfg)
        self.log_temperature = jnp.log(jnp.asarray(cfg.score_scale))
        self.score_scale = 1.0

    def __call__(self, x, y):
        return jnp.exp(self.log_temperature) * super().__call__(x, y)


def build_candidate(name, key, task, cfg):
    if name == 'stock':
        return make_critic('infonce', key, task.task.dim_x, task.task.dim_y,
                           cfg.critic, cfg.search.batch_size)[0]
    if name == 'current':
        return make_critic('infonce_representation', key, task.task.dim_x, task.task.dim_y,
                           cfg.critic, cfg.search.batch_size)[0]
    architecture = cfg.search.architectures[name]
    critic = LearnedScaleCritic if architecture.learn_scale else CandidateCritic
    return critic(key, task.task.dim_x, task.task.dim_y, architecture)


@hydra.main(version_base=None, config_path='config', config_name='architecture_search')
def main(cfg):
    assert cfg.search.batch_size == 256
    assert cfg.train.steps == 10000 and cfg.train.learning_rate == .1
    out = initialize_output(cfg)
    records = []
    for task_name in cfg.task_names:
        task = OracleTask(cfg.tasks[task_name], cfg.mi_samples)
        for seed in cfg.seeds:
            data, key, fit_key = prepare_data(task, cfg, seed, out / task_name / f'seed_{seed}')
            held_out = data['test_indices']
            # Reserved draw is never used by BMI's training/early stopping.
            tx, ty, truth = task.sample(cfg.search.test_samples, sample_key(seed, cfg.search.test_stream))
            tx = (tx - data['mean_x']) / data['scale_x']
            ty = (ty - data['mean_y']) / data['scale_y']
            for candidate in cfg.search.candidates:
                directory = out / task_name / f'seed_{seed}' / candidate
                directory.mkdir(parents=True, exist_ok=True)
                metric_path = directory / 'metrics.json'
                if metric_path.exists():
                    records.append(json.loads(metric_path.read_text()))
                    continue
                model = build_candidate(candidate, key, task, cfg)
                parameters = parameter_count(model)
                model, training = train_model(model, 'infonce_representation', data, cfg,
                                              cfg.search.batch_size, fit_key, directory)
                pmi, raw, mi = evaluate(model, 'infonce_representation',
                    jnp.asarray(data['x'][held_out]), jnp.asarray(data['y'][held_out]), cfg.search.batch_size)
                test_pmi, test_raw, test_mi = evaluate(model, 'infonce_representation', tx, ty, cfg.search.batch_size)
                row = dict(task=task_name, seed=seed, candidate=candidate, parameters=parameters,
                    training_steps=training['steps'], train_seconds=training['seconds'],
                    mi_true=float(task.task.mutual_information), validation_mi=mi,
                    validation_mi_abs_error=abs(mi - float(task.task.mutual_information)),
                    **{f'validation_{k}':v for k,v in errors(pmi,data['truth'][held_out]).items()},
                    test_mi=test_mi, test_mi_abs_error=abs(test_mi - float(task.task.mutual_information)),
                    **{f'test_{k}':v for k,v in errors(test_pmi,truth).items()})
                if isinstance(model, LearnedScaleCritic):
                    row['initial_scale'] = float(cfg.search.architectures[candidate].score_scale)
                    row['final_scale'] = float(jnp.exp(model.log_temperature))
                np.savez_compressed(directory / 'predictions.npz', validation_pmi=pmi,
                    validation_raw=raw, validation_truth=data['truth'][held_out],
                    test_x=tx, test_y=ty, test_pmi=test_pmi, test_raw=test_raw, test_truth=truth)
                write_json(metric_path, row)
                records.append(row)
                print(f'{task_name} seed={seed} {candidate}: MI={mi:.3f} GT={row["mi_true"]:.3f} PMI_MAE={row["validation_pmi_mae"]:.3f} params={parameters}', flush=True)
        pd.DataFrame(records).to_csv(out / 'results.csv', index=False)
        jax.clear_caches()
    frame = pd.DataFrame(records)
    frame.groupby(['task','candidate'])[['validation_mi','validation_mi_abs_error','validation_pmi_mae',
        'test_mi','test_mi_abs_error','test_pmi_mae','parameters','training_steps']].agg(['mean','std']).to_csv(out / 'summary.csv')
    write_json(out / 'complete.json', dict(fits=len(records), complete=True))


if __name__ == '__main__':
    main()
