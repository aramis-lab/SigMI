# SigMI

## Installation and Setup

Install pixi using the [official install script](https://pixi.prefix.dev/latest/installation/). This will install pixi in your user's home directory.

No further setup is required, pixi will automatically ensure a correct environment is present once you run the first command. Environments are placed in the project directory.

Run commands from the repository root. Hydra uses that directory as
`project_root`; dataset caches and logging caches stay inside the project.
Multiruns use the local launcher by default. For a Slurm H100 allocation,
select `hydra/launcher=h100` and supply your site's account and queue settings.
W&B is disabled by default; set `wandb.entity` when enabling it.

The paper's RF9 and RF17 evaluation configs expect model bundles under
`checkpoints/sigmi9_mask07/` and `checkpoints/sigmi17_mask07/`. Each bundle
contains `checkpoints/last-100000.ckpt`, `.hydra/config.yaml`, and
`code_snapshot/`. These artifacts and datasets are not included in the source
checkout. Override the metric's `checkpoint_dir`, `config_path`, and
`snapshot_dir` to evaluate a new training run. Before distributing bundles,
sanitize saved configs, logs, checkpoint metadata, and code snapshots too.

## Pipeline

### Preprocess ReMIND

```bash
# set constants at top of script
pixi run python -m utils.scripts.preprocess_remind
```

### Run a script locally

```bash
# configure in config/
pixi run python train_discriminator.py run.name=somerunname
```

### LUMIR Learn2Reg 2025 registration

Translate the official challenge JSON once after placing the data in
`ds/lumir`:

```bash
pixi run python -m utils.scripts.convert_lumir_metadata
```

`config/data/lumir.yaml` treats that translated file as fixed metadata and
never regenerates or repartitions it. The official `validation` pairs map to
the registration framework's `test` split because these are the challenge
evaluation cases. The downloadable `simplelabelsVal` maps provide coarse local
Dice/HD95 checks; the leaderboard evaluates the same exported fields with
hidden fine labels and landmarks.

LUMIR metadata retains every official pair for leaderboard export, while local
registration defaults to `dataset.annotated_only=true`. Set
`eval.registration.dataset.annotated_only=false` to register and export every
official pair. Missing local annotations then skip metric computation but not
registration or export.

For example, inspect the resolved LUMIR/LoCoR registration config with:

```bash
pixi run python eval_registration.py \
    --cfg job \
    --package eval.registration \
    run.name=reg_lumir_locor \
    data@eval.registration.data=lumir \
    +ablations/registration_benchmark=locor
```

The unzipped submission tree is written under
`registration_eval/exports/lumir_learn2reg_2025/`. Zip it manually for upload.

### Learn2Reg abdomen MR-CT 2021 metadata

The `abdomen` data config loads `eval/registration/splits/abdomen.json`,
with four validation and four test pairs shared by all metrics.

### Category-aware registration folds

Generate complete fold metadata beside an existing dataset JSON. Within every
included category, fold `i` takes source positions `i, i+k, i+2k, ...` as
validation and uses the remaining eligible pairs as test. The generated JSONs
record the stride, source checksum, category sizes, and exact assignments.

```bash
# abdomen: four folds with two validation pairs each
pixi run python -m utils.scripts.create_registration_folds \
    ds/learn2reg_abdomen_mrct_2021/dataset_metadata.json \
    --source-split train \
    --n-folds 4

# LUMIR: three folds with three validation pairs from each local category
pixi run python -m utils.scripts.create_registration_folds \
    ds/lumir/dataset_metadata.json \
    --source-split test \
    --n-folds 3 \
    --exclude-category in_domain_landmark
```

The output files are named `dataset_metadata_fold_0.json`, etc. Select or
sweep them without repeating the dataset directory:

```bash
eval.registration.data.metadata.filename=dataset_metadata_fold_0.json,dataset_metadata_fold_1.json,dataset_metadata_fold_2.json
```

For fold HPO, also set `eval.registration.dataset.split=val` and
`eval.registration.dataset.n_samples=null`; the existing HPO profiles otherwise
cap tuning at three pairs. Run final registration from the same fold JSON with
`eval.registration.dataset.split=test`.

Registration HPO handles the launchers' `SIGUSR1@90` timeout warning by calling
`scontrol requeue`, like training (including individual Slurm array tasks).
The restarted job reopens its SQLite study and retries the unfinished trial with
the same parameters and trial number. Completed trials and complete evaluation
results are reused; an interrupted evaluation restarts from its beginning.
Keep one worker per study directory. Resume uses the same output directory and
configuration, and HEBO rebuilds its observations from the persisted trials.
HEBO proposal RNGs use `sampler.seed + trial.number`; each proposal and its Sobol
cursor are stored together in SQLite before parameters are evaluated. Evaluation
uses `search.seed`, and posterior selection uses `sampler.seed`. Thus restarting
does not change the search sequence given identical evaluation scores. Studies
created before this resume format must use a new output directory.

Aggregate the completed fold registration multirun with:

```bash
pixi run areg <multirun-id>
```

In addition to the per-run report, this writes
`areg_results/fold_aggregate.csv` with metrics pooled over all fold test sample
evaluations. It reports both the number of evaluations and unique sample IDs
because test complements repeat samples across folds.

### Run a script on slurm

```bash
# configure in config/
# make sure to set the desired hydra/launcher slurm config
pixi run python train_discriminator.py run.name=somerunname -m
```

The `-m` flag starts hydra's multirunner, which is configured to do the following:

- copy the code to the multirun directory
- symlink dataset and output directories into this code copy
- submit all runs of the multirun from this code copy

Note that while this always uses hydra's multirun mechanism, it can also be used for single runs by just omitting to specify multiple values for any config keys.

**Attention**:

- only code files tracked by git are copied, so any untracked code files have to be `git add`ed.
  - keep in mind this includes renamed files

### Sync offline W&B runs

Compute jobs log W&B runs offline. A SLURM requeue writes another offline
segment with the same run id, so sync through the repo wrapper to append those
segments into the same W&B run:

```bash
pixi run python utils/scripts/sync_wandb.py
```

Limit a sync to one run or multirun by its run id prefix:

```bash
pixi run wsync example_run
```

Use `--dry-run` first to print the planned `wandb sync` commands:

```bash
pixi run wsync-dry-run example_run
```

### Restart a job from a multirun snapshot

If a SLURM job is interrupted and needs to be restarted, run it directly from
the snapshot directory — **not** from the project root. The config is read from
the snapshot's own `config/` directory, so it reflects the code as it was when
the run was submitted. Config files in the snapshot are frozen; any changes to
hyperparameters must be passed as CLI overrides.

```bash
cd outputs_multirun/<run_id>/code_snapshot
pixi run python train_discriminator.py \
    -m \
    run.name=<original_run_name> \
    train.resume.enabled=true \
    train.resume.ckpt_path=<path/to/checkpoint.ckpt> \
    [other overrides...]
```

This starts a run that resumes from the given checkpoint. Because the config is
sourced from the snapshot, all architecture and data processing settings are
identical to the original run. Use CLI overrides for anything that differs (e.g.
number of epochs, learning rate schedule).
