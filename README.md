# SigMI

## Setup

Run all commands from the repository root with Pixi installed. Training and
GPU registration require a CUDA-capable GPU.

```bash
pixi install
```

Datasets and pretrained weights are not included. Prepare the data at these
paths, or override the corresponding paths in `config/data/`:

| Data | Location |
| --- | --- |
| Synthetic training images and segmentations | `ds/synthetic/` (layout in `config/data/synthetic.yaml`) |
| LuMIR | `ds/lumir/` |
| Abdomen MR-CT | `ds/learn2reg_abdomen_mrct_2021/` |
| RESECT, including preprocessed US images | `ds/resect/` |
| Preprocessed TRUSTED | `ds/trusted_preprocessed/` |

Registration uses the supplied splits in `eval/registration/splits/`. File
paths in those JSONs are relative to each dataset root; preserve their layout
and splits. For TRUSTED preprocessing:

```bash
pixi run python -m utils.scripts.preprocess_trusted \
  --input-dir ds/TRUSTED_dataset_for_nsd \
  --output-dir ds/trusted_preprocessed
```

The Anatomix baseline needs its released weights at
`third_party/anatomix/model-weights/anatomix.pth`. SynthMorph needs Singularity
and the `freesurfer/synthmorph:4` image at `containers/synthmorph-4.sif`.
MultiGradICON downloads its released weights on first use.

## Train SigMI R9 and R17

Both variants train for 100,000 optimizer steps on synthetic data with masking
probability 0.7. Run each command once in a fresh output directory. Preserve
the model implementation alongside the checkpoint for evaluation:

```bash
mkdir -p checkpoints/sigmi9_mask07/code_snapshot
cp -R discriminator checkpoints/sigmi9_mask07/code_snapshot/
pixi run python train_discriminator.py \
  +ablations/receptive_field=rf9_mask07 \
  run.name=sigmi9_mask07 \
  hydra.run.dir=checkpoints/sigmi9_mask07
```

```bash
mkdir -p checkpoints/sigmi17_mask07/code_snapshot
cp -R discriminator checkpoints/sigmi17_mask07/code_snapshot/
pixi run python train_discriminator.py \
  +ablations/receptive_field=rf17_mask07 \
  run.name=sigmi17_mask07 \
  hydra.run.dir=checkpoints/sigmi17_mask07
```

Each directory will contain `.hydra/config.yaml`, the copied model code, and
`checkpoints/last-100000.ckpt`. The experiment configs below use these locations
and the final checkpoint, not a validation-selected checkpoint.

## Section 4.1: MI and PMI Estimation

This study trains its own critics; it does not use the R9/R17 image models.
Run the full suite in the separate BMI environment:

```bash
pixi run -e bmi python -m pmi_estimation_bmi.run \
  output_dir=pmi_estimation_bmi/results/v2_bmm
```

`pmi_estimation_bmi/config/suite.yaml` specifies the tasks, estimators, batch
sizes, seeds, and reference-set experiments. The runner resumes compatible
partial runs; use a new output directory after changing the configuration.
Successful completion writes `complete.json` in the output directory.

## Section 4.2: Registration Similarities (Table 1)

Run one configuration, for example R9 with ConvexAdam on LuMIR:

```bash
pixi run python eval_registration.py \
  run.name=table1_lumir_ca_sigmi9_mask07 \
  eval/registration=table1/lumir_ca_sigmi9_mask07 \
  data@eval.registration.data=lumir \
  eval.registration.dataset.split=test
```

To run all 96 configurations sequentially:

```bash
for config in config/eval/registration/table1/*.yaml; do
  name=$(basename "$config" .yaml)
  dataset=${name%%_*}
  pixi run python eval_registration.py \
    "run.name=table1_${name}" \
    "eval/registration=table1/${name}" \
    "data@eval.registration.data=${dataset}" \
    eval.registration.dataset.split=test || break
done
```

The supplied configs contain the selected hyperparameters for each dataset,
solver, and similarity. `ca`, `svf`, and `syn` select ConvexAdam, MultiResSVF,
and FireANTs SyN, respectively.

## Section 4.3: Registration Methods (Table 2)

Run the eight baseline configurations on LuMIR and RESECT:

```bash
for config in config/eval/registration/table2/*.yaml; do
  name=$(basename "$config" .yaml)
  pixi run python eval_registration.py \
    "run.name=table2_${name}" \
    "eval/registration=table2/${name}" \
    eval.registration.dataset.split=test || break
done
```

Each config selects its dataset and baseline: LoCoR, ANTs SyN, SynthMorph,
or MultiGradICON. The SigMI results reuse the corresponding Table 1 runs.

Registration outputs are written to
`outputs/<timestamp>_<run.name>/registration_eval/`, including per-case metrics
and `results.json`. Check the run log and expected per-case coverage before
treating a run as complete; process exit status alone is not sufficient.
