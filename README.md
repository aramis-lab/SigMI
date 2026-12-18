<div align="center">

<h1>SigMI: Sigmoid Contrastive Models<br>Estimate Pointwise Mutual Information</h1>

<p>
  Nicolas Stellwag<sup>1,2,3,4</sup> &nbsp;·&nbsp;
  Caterina Galatà<sup>1,2</sup> &nbsp;·&nbsp;
  Romain Valabregue<sup>1</sup><br>
  William M. Wells III<sup>3,5</sup> &nbsp;·&nbsp;
  Nazim Haouchine<sup>3,4</sup> &nbsp;·&nbsp;
  Reuben Dorent<sup>1,2,6</sup>
</p>

<p>
  <sup>1</sup>Paris Brain Institute (ICM) &nbsp;
  <sup>2</sup>Inria &nbsp;
  <sup>3</sup>Brigham and Women's Hospital &nbsp;
  <sup>4</sup>Harvard Medical School<br>
  <sup>5</sup>MIT CSAIL &nbsp;
  <sup>6</sup>Sorbonne Université, CNRS, Inserm, AP-HP, Hôpital de la Pitié-Salpêtrière
</p>

<p>
  <a href="https://arxiv.org/abs/2612.00292"><img src="https://img.shields.io/badge/arXiv-2612.00292-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://nicostellwag.github.io/sigmi"><img src="https://img.shields.io/badge/Project-Page-1f6feb?style=for-the-badge&logo=githubpages&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/NicoStellwag/sigmi"><img src="https://img.shields.io/badge/Hugging%20Face-Models-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face models"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge" alt="License: MIT"></a>
</p>

</div>

## Overview

We make explicit that SigLIP and a bias correction give calibrated pointwise
mutual information estimates. The SigLIP logit already is PMI, offset by the
log odds of the batch's class prior $\pi = 1/B$. After subtracting that offset,
the scaled dot product of two embeddings is PMI in nats, at any training batch
size:

$$\widehat{\mathrm{PMI}}(u,v) = t\,\langle \varphi_\theta(u), \psi_\theta(v)\rangle + b - \log\frac{\pi}{1-\pi}.$$

We train a SigMI for 3D medical images: a fully convolutional encoder, trained
only on domain-randomized synthetic images from five brain label maps, that
gives every voxel an embedding of the small patch around it. Element-wise
scaled and shifted dot products of the embedding fields give a local PMI map.

<p align="center">
  <img src="assets/teaser.png" alt="Embeddings of moving MRI, fixed CT and registered MRI and their local PMI maps" width="100%">
  <br>
  <em>Embedding fields of a moving MRI, a fixed CT and the registered MRI. Their
  dot product is local PMI: low before registration, high after.</em>
</p>

## Pretrained models

Trained checkpoints for SigMI-R9, -R17, and -R33 are available on
[Hugging Face](https://huggingface.co/NicoStellwag/sigmi) and load without this
repository (`pip install torch transformers`):

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained("NicoStellwag/sigmi", subfolder="r17", trust_remote_code=True)
model = model.eval()                     # on cpu, also pass inference_dtype="float32"

# volumes are float tensors [B, 1, X, Y, Z] with intensities in [0, 1]
preprocess = lambda volume: (volume - volume.min()) / (volume.max() - volume.min())
fixed, moving = preprocess(torch.rand(1, 1, 64, 64, 64)), preprocess(torch.rand(1, 1, 64, 64, 64))

z_fixed = model.encode(fixed)            # [B, 128, X-16, Y-16, Z-16]
z_moving = model.encode(moving)
logits = model.logit(z_fixed, z_moving)  # temperature * cosine + bias
pmi = model.pmi(logits)                  # [B, 1, X-16, Y-16, Z-16], in nats
```

For more examples, including other receptive fields, registration losses, masks, and cost
volumes for discrete solvers, visit the
[model page](https://huggingface.co/NicoStellwag/sigmi).

To use SigMI with registration solvers from the paper experiments, clone this repository.
`discriminator_from_hf` turns a hub model into this repository's model class, so every
registration solver can use it. For example, to register two masked NIfTI images with
MultiresSVF and SigMI-R9:

```python
import nibabel as nib
import torch
from omegaconf import OmegaConf
from transformers import AutoModel

from data.registration_transforms import load_foreground_mask, load_native_nifti_tensor_raw
from eval.metrics.sigmi import SigMIMetric
from eval.registration.solvers.multires_svf import MultiResSVFSolver
from utils.huggingface import discriminator_from_hf

# grab SigMI-R9 weights from huggingface
hf_model = AutoModel.from_pretrained("NicoStellwag/sigmi", subfolder="r9", trust_remote_code=True)
metric_cfg = OmegaConf.load("config/eval/metric/sigmi.yaml")
metric = SigMIMetric(metric_cfg=metric_cfg, model=discriminator_from_hf(hf_model))

# Instantiate registration solver
# Example here using MultiresSVF schedule for LuMIR plus the hyperparameters selected for SigMI-R9 there.
# the selected hyperparameters of every dataset, solver, and model are in
# config/eval/registration/table1/<dataset>_<solver>_<model>.yaml,
# each extending the schedule named in its defaults list from config/eval/registration/solver/.
solver_cfg = OmegaConf.merge(
    OmegaConf.load("config/eval/registration/solver/svf_lumir.yaml"),
    OmegaConf.load("config/eval/registration/table1/lumir_svf_sigmi9_mask07.yaml").solver,
)
solver_cfg.use_masks = True
solver = MultiResSVFSolver(OmegaConf.create({"solver": solver_cfg}), device="cuda")

fixed, _, fixed_affine = load_native_nifti_tensor_raw("fixed.nii.gz")      # [1, 1, X, Y, Z]
moving, _, moving_affine = load_native_nifti_tensor_raw("moving.nii.gz")
sample = {
    "fixed": fixed, "fixed_nifti_affine": fixed_affine,
    "fixed_mask": load_foreground_mask("fixed_mask.nii.gz"),       # valid voxels, same grid as fixed
    "moving": moving, "moving_nifti_affine": moving_affine,
    "moving_mask": load_foreground_mask("moving_mask.nii.gz"),
    "initial_affine": torch.eye(4),
}
solution = solver.register(metric, sample, sample_dir=None)
solution["displacement"]                 # [3, X, Y, Z] fixed-to-moving voxel displacement
nib.save(nib.Nifti1Image(solution["warped_moving"][0, 0].numpy(), fixed_affine.numpy()), "warped.nii.gz")
```

## Reproducing the paper

This repository contains the code and configurations to reproduce the
experiments of the paper:

| Experiment | Entry point | Configuration |
| --- | --- | --- |
| Training SigMI and InfoNCE encoders | `train_discriminator.py` | `config/ablations/` |
| PMI estimation on BMI v2 | `pmi_estimation_bmi/run.py` | `pmi_estimation_bmi/config/suite.yaml` |
| Similarity measures across datasets and solvers | `eval_registration.py` | `config/eval/registration/table1/` |
| SigMI vs. InfoNCE, receptive field and batch size | `eval_registration.py` | `config/eval/registration/table1/*infonce*`, `*_mbs*` |
| Field-of-view masking ablation | `eval_registration.py` | `config/eval/registration/table1/*_nomask` |
| Full registration methods | `eval_registration.py` | `config/eval/registration/table2/` |
| Hyperparameter search on validation pairs | `optimize_registration.py` | `config/eval/registration/hpo/` |
| Local PMI before and after registration | `registration_score_eval.py` | `config/eval/registration_score/` |

## Setup

Install [Pixi](https://pixi.prefix.dev/latest/installation/) and run all
commands from the repository root. Training and GPU registration require a
CUDA-capable GPU.

```bash
pixi install
```

Hydra uses the repository root as `project_root`. Multiruns use the local
launcher by default; `config/hydra/launcher/h100.yaml` is a Slurm template to
fill in with your site's account and queue. W&B is disabled by default.

### Data

Datasets and third-party weights are not included. Prepare the data at these
paths, or override the corresponding paths in `config/data/`:

| Data | Location | Preparation |
| --- | --- | --- |
| Synthetic training images and segmentations | `ds/synthetic/` | layout in `config/data/synthetic.yaml` |
| LuMIR (Learn2Reg 2025) | `ds/lumir/` | `utils/scripts/convert_lumir_metadata.py` |
| Abdomen MR-CT (Learn2Reg 2021) | `ds/learn2reg_abdomen_mrct_2021/` | released layout |
| RESECT (CuRIOUS 2018 protocol) | `ds/resect/` | `utils/scripts/convert_curious2018_metadata.py` |
| TRUSTED | `ds/trusted_preprocessed/` | `utils/scripts/preprocess_trusted.py` |

Registration uses the validation/test splits in `eval/registration/splits/`.
File paths in those JSONs are relative to each dataset root. The preparation
scripts are run as modules, for example for TRUSTED:

```bash
pixi run python -m utils.scripts.preprocess_trusted \
  --input-dir ds/TRUSTED_dataset_for_nsd \
  --output-dir ds/trusted_preprocessed
```

See `eval/registration/TRUSTED.md` for details on TRUSTED.

### Baselines

The Anatomix baseline needs its released weights at
`third_party/anatomix/model-weights/anatomix.pth`. SynthMorph needs Singularity
and the `freesurfer/synthmorph:4` image at `containers/synthmorph-4.sif`.
multiGradICON downloads its released weights on first use.

## Training

All models train for 100,000 optimizer steps on synthetic data. Each evaluation
config in `config/eval/metric/` expects a model bundle at
`checkpoints/<name>/` holding `checkpoints/last-100000.ckpt`,
`.hydra/config.yaml`, and a copy of the model code in `code_snapshot/`. For
example, SigMI-R9 with field-of-view masking probability 0.7:

```bash
mkdir -p checkpoints/sigmi9_mask07/code_snapshot
cp -R discriminator checkpoints/sigmi9_mask07/code_snapshot/
pixi run python train_discriminator.py \
  +ablations/receptive_field=rf9_mask07 \
  run.name=sigmi9_mask07 \
  hydra.run.dir=checkpoints/sigmi9_mask07
```

The other models change only the name and the overrides:

| Bundle name | Overrides |
| --- | --- |
| `sigmi{9,17,33}_mask07` | `+ablations/receptive_field=rf{9,17,33}_mask07` |
| `sigmi{9,17,33}_nomask` | `+ablations/receptive_field=rf{9,17,33}` |
| `infonce{9,17,33}_mask07` | `+ablations/receptive_field=rf{9,17,33}_mask07 discriminator.loss=infonce` |
| `sigmi17_mask07_mbs{4,8,16,64}` | `+ablations/receptive_field=rf17_mask07 +ablations/micro_batch=mbs{4,8,16,64}` |
| `infonce17_mask07_mbs{4,8,16,64}` | as above, plus `discriminator.loss=infonce` |

The final checkpoint is used, not a validation-selected one.

## PMI estimation

This study trains its own critics on the BMI v2 tasks and does not use the
image models. Run the full suite in the separate BMI environment:

```bash
pixi run -e bmi python -m pmi_estimation_bmi.run \
  output_dir=pmi_estimation_bmi/results/v2_bmm
```

`pmi_estimation_bmi/config/suite.yaml` specifies the tasks, estimators, batch
sizes, seeds, and reference-set experiments. The runner resumes compatible
partial runs; use a new output directory after changing the configuration.
Successful completion writes `complete.json` in the output directory.

## Registration

### Similarity measures

`config/eval/registration/table1/` holds one config per dataset, solver, and
similarity measure, named `<dataset>_<solver>_<measure>`, with the
hyperparameters selected on the validation pairs. `svf`, `ca`, and `syn` select
MultiresSVF, ConvexAdam, and FireANTs SyN. Run one configuration on the test
pairs, for example SigMI-R9 with MultiresSVF on LuMIR:

```bash
pixi run python eval_registration.py \
  run.name=lumir_svf_sigmi9_mask07 \
  eval/registration=table1/lumir_svf_sigmi9_mask07 \
  eval.registration.dataset.split=test
```

To run all of them sequentially:

```bash
for config in config/eval/registration/table1/*.yaml; do
  name=$(basename "$config" .yaml)
  pixi run python eval_registration.py \
    "run.name=${name}" \
    "eval/registration=table1/${name}" \
    eval.registration.dataset.split=test || break
done
```

The directory also covers the InfoNCE comparison (`infonce*`), the training
batch size comparison (`*_mbs*`), and the models trained without
field-of-view masking (`*_nomask`).

### Full registration methods

LoCoR, ANTs SyN, SynthMorph, and multiGradICON on LuMIR and RESECT:

```bash
for config in config/eval/registration/table2/*.yaml; do
  name=$(basename "$config" .yaml)
  pixi run python eval_registration.py \
    "run.name=${name}" \
    "eval/registration=table2/${name}" \
    eval.registration.dataset.split=test || break
done
```

The SigMI results in this comparison reuse the MultiresSVF runs above.

### Hyperparameter search

The supplied configs already contain the selected hyperparameters.
`optimize_registration.py` reruns the search on the validation pairs with the
search spaces in `config/eval/registration/hpo/`, and
`utils/scripts/generate_table1_solver_configs.py` and
`utils/scripts/generate_full_registration_test_configs.py` turn finished
studies into test configs.

### Outputs

Registration outputs are written to
`outputs/<timestamp>_<run.name>/registration_eval/`, including per-case metrics
and `results.json`. Check the run log and the expected per-case coverage before
treating a run as complete; process exit status alone is not sufficient.

## Citation

```bibtex
@article{stellwag2026sigmi,
  title   = {SigMI: Sigmoid Contrastive Models Estimate Pointwise Mutual Information},
  author  = {Stellwag, Nicolas and Galat{\`a}, Caterina and Valabregue, Romain and
             Wells III, William M. and Haouchine, Nazim and Dorent, Reuben},
  journal = {arXiv preprint arXiv:2612.00292},
  year    = {2026}
}
```

## License

This code is released under the [MIT License](LICENSE). Third-party code
vendored under `eval/` and `pmi_estimation_bmi/` keeps its original license,
included next to it.
