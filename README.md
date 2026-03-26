# MIEst

## Installation and Setup

Install pixi using the [official install script](https://pixi.prefix.dev/latest/installation/). This will install pixi in your user's home directory.

No further setup is required, pixi will automatically ensure a correct environment is present once you run the first command. Environments are placed in the project directory.

## Pipeline

### Preprocess ReMIND

```bash
# set constants at top of script
pixi run python preprocess_remind.py
```

### Run a script locally

```bash
# configure in config/
pixi run python train_discriminator.py run.name=somerunname
```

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
