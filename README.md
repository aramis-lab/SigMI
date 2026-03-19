# MIEst

## Installation and Setup

Install pixi using the [official install script](https://pixi.prefix.dev/latest/installation/). This will install pixi in your user's home directory.

No further setup is required, pixi will automatically ensure a correct environment is present once you run the first command. Environments are placed in the project directory.

## Pipeline

#### 1. Preprocess ReMIND
```bash
# set constants at top of script
pixi run python preprocess_remind.py
```
