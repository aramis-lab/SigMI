"""diagnose sigmoid stability before choosing a shared representation architecture.

Uses BMI's sampling, Adam and objectives; explicitly saves the best validation
critic and gives candidate fits a longer, configured convergence window.
"""

from pathlib import Path
from time import perf_counter
import json
import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from omegaconf import OmegaConf
from bmi.estimators.neural._basic_training import get_batch
from bmi.estimators.neural._critics import MLP
from pmi_estimation_bmi.architecture_search import LearnedScaleCritic
from pmi_estimation_bmi.critics import OBJECTIVES, parameter_count
from pmi_estimation_bmi.evaluation import evaluate, errors, validation_objective
from pmi_estimation_bmi.run import initialize_output, prepare_data, write_json
from pmi_estimation_bmi.tasks import OracleTask, sample_key


class SigmoidRepresentation(LearnedScaleCritic):
    bias: jax.Array

    def __init__(self, key, dx, dy, cfg, batch):
        super().__init__(key, dx, dy, cfg)
        self.bias = -jnp.log(jnp.asarray(batch - 1.0))

    def __call__(self, x, y):
        return super().__call__(x, y) + self.bias


class SigmoidConcat(eqx.Module):
    critic: MLP
    bias: jax.Array

    def __init__(self, key, dx, dy, hidden, batch):
        self.critic = MLP(key, dx, dy, hidden)
        self.bias = -jnp.log(jnp.asarray(batch - 1.0))

    def __call__(self, x, y):
        return self.critic(x, y) + self.bias


def build(key, task, arm, cfg):
    dx, dy = task.task.dim_x, task.task.dim_y
    if arm.architecture == 'concat':
        if arm.method == 'sigmi':
            return SigmoidConcat(key, dx, dy, list(cfg.critic.concat_hidden), cfg.search.batch_size)
        return MLP(key, dx, dy, list(cfg.critic.concat_hidden))
    architecture = cfg.search.architectures[arm.architecture]
    assert architecture.score_scale == 10.0
    if arm.method == 'sigmi':
        return SigmoidRepresentation(key, dx, dy, architecture, cfg.search.batch_size)
    assert arm.method == 'infonce_representation'
    return LearnedScaleCritic(key, dx, dy, architecture)


def train(model, arm, data, key, cfg, destination):
    """save best and final critics separately; stop on held-out objective only."""
    marker = destination / 'training.json'
    if marker.exists():
        return eqx.tree_deserialise_leaves(destination / 'best.eqx', model), json.loads(marker.read_text())
    optimizer = optax.adam(arm.learning_rate)
    state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    objective = OBJECTIVES[arm.method]
    validation = eqx.filter_jit(validation_objective(arm.method, cfg.search.batch_size))

    @eqx.filter_jit
    def step(model, state, x, y):
        value, grad = eqx.filter_value_and_grad(lambda m: -objective(m, x, y))(model)
        updates, state = optimizer.update(grad, state, eqx.filter(model, eqx.is_inexact_array))
        return eqx.apply_updates(model, updates), state, -value

    ix, vx = data['train_indices'], data['test_indices']
    x, y = jnp.asarray(data['x'][ix]), jnp.asarray(data['y'][ix])
    xv, yv = jnp.asarray(data['x'][vx]), jnp.asarray(data['y'][vx])
    best_score, stale, best_step = -float('inf'), 0, 0
    history, train_history = [], []
    best = model
    start = perf_counter()
    for n, batch_key in enumerate(jax.random.split(key, cfg.train.steps), 1):
        bx, by = get_batch(x, y, batch_key, cfg.search.batch_size)
        model, state, value = step(model, state, bx, by)
        train_history.append([n, float(value)])
        if n % cfg.train.log_every == 0:
            score = float(validation(model, xv, yv))
            assert np.isfinite(score)
            history.append([n, score])
            if score > best_score:
                best, best_score, best_step, stale = model, score, n, 0
                eqx.tree_serialise_leaves(destination / 'best.eqx', best)
            else:
                stale += 1
            if n >= arm.min_steps and stale >= arm.patience:
                break
    eqx.tree_serialise_leaves(destination / 'last.eqx', model)
    metadata = dict(steps=n, best_step=best_step, best_validation_objective=best_score,
        seconds=perf_counter()-start, validation_objective=history, train_objective=train_history)
    write_json(marker, metadata)
    return best, metadata


@hydra.main(version_base=None, config_path='config', config_name='stability_search')
def main(cfg):
    assert cfg.search.batch_size in (16, 64, 256)
    assert cfg.search.phase in ('development', 'confirmation')
    out = initialize_output(cfg)
    records = []
    for name in cfg.task_names:
        task = OracleTask(cfg.tasks[name], cfg.mi_samples)
        for seed in cfg.seeds:
            data, key, fit_key = prepare_data(task, cfg, seed, out/name/f'seed_{seed}')
            vx = data['test_indices']
            for arm_name in cfg.search.arm_names:
                arm = cfg.search.arms[arm_name]
                d = out/name/f'seed_{seed}'/arm_name
                d.mkdir(parents=True, exist_ok=True)
                if (d/'metrics.json').exists():
                    records.append(json.loads((d/'metrics.json').read_text()))
                    continue
                model = build(key, task, arm, cfg)
                parameters = parameter_count(model)
                model, training = train(model, arm, data, fit_key, cfg, d)
                pmi, raw, mi = evaluate(model, arm.method, jnp.asarray(data['x'][vx]),
                    jnp.asarray(data['y'][vx]), cfg.search.batch_size)
                row = dict(task=name, seed=seed, arm=arm_name, method=arm.method,
                    architecture=arm.architecture, learning_rate=arm.learning_rate,
                    parameters=parameters, steps=training['steps'], best_step=training['best_step'],
                    seconds=training['seconds'], mi_true=float(task.task.mutual_information),
                    validation_mi=mi, validation_mi_abs_error=abs(mi-float(task.task.mutual_information)),
                    validation_near_zero=bool(abs(pmi.mean()) < .02 and pmi.std() < .02),
                    validation_pmi_sd=float(pmi.std()),
                    **{f'validation_{k}':v for k,v in errors(pmi,data['truth'][vx]).items()})
                arrays = dict(validation_pmi=pmi, validation_truth=data['truth'][vx], validation_raw=raw)
                if arm.architecture != 'concat':
                    row['final_scale'] = float(jnp.exp(model.log_temperature))
                # Do not even generate test results during model selection.
                if cfg.search.phase == 'confirmation':
                    tx,ty,truth = task.sample(cfg.search.test_samples, sample_key(seed,cfg.search.test_stream))
                    tx=(tx-data['mean_x'])/data['scale_x'];ty=(ty-data['mean_y'])/data['scale_y']
                    pmi,raw,mi=evaluate(model,arm.method,tx,ty,cfg.search.batch_size)
                    row.update(test_mi=mi,test_mi_abs_error=abs(mi-float(task.task.mutual_information)),
                        test_near_zero=bool(abs(pmi.mean())<.02 and pmi.std()<.02),
                        **{f'test_{k}':v for k,v in errors(pmi,truth).items()})
                    arrays.update(test_pmi=pmi,test_truth=truth,test_raw=raw,test_x=tx,test_y=ty)
                np.savez_compressed(d/'predictions.npz',**arrays)
                write_json(d/'metrics.json',row)
                records.append(row)
                pd.DataFrame(records).to_csv(out/'results.csv',index=False)
                print(f'{name} seed={seed} {arm_name}: MAE={row["validation_pmi_mae"]:.4f} MIerr={row["validation_mi_abs_error"]:.4f} collapse={row["validation_near_zero"]} steps={training["steps"]}',flush=True)
        # Each Slurm shard handles one task; process exit releases compiled executables.
    write_json(out/'complete.json',dict(fits=len(records),complete=True))


if __name__ == '__main__':
    main()
