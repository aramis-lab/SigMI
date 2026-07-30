# HEBO sampler adapter provenance

`hebo_sampler.py` implements the fixed-space, sequential subset of OptunaHub's
MIT-licensed `samplers/hebo` adapter.

- upstream repository: https://github.com/optuna/optunahub-registry
- upstream path: `package/samplers/hebo/sampler.py`
- inspected upstream commit: `a2b07129160c004da894c2ccbe1ff2fee05d6614`
- upstream author: Hideaki Imamura

The local adapter removes dynamic OptunaHub downloads, multi-objective support,
and distributed constant-liar behavior. It adds restoration from completed
Optuna trials so a sequential registration study can resume from SQLite.
