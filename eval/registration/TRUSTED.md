# TRUSTED registration evaluation

This integration uses the released paired kidney CT/3DUS data from
Ndzimbong et al., Scientific Data 2025, DOI `10.1038/s41597-025-04467-1`.
It does not require meshes, the authors' runtime dependencies, new solvers,
or inverse displacement fields. Select our existing solver and metric normally.

## Preparation

Run locally where the released data is available, or run the same command on
Jean Zay after reviewing/transferring the code. Use a new output directory:

```bash
pixi run python -m utils.scripts.preprocess_trusted \
  --input-dir ds/TRUSTED_dataset_for_nsd \
  --output-dir ds/trusted_preprocessed
```

The only optional argument is `--noise-std-mm {0,2,4,6,8,10}`, default 0.
The script reads the **released matrices**, including the five released
repetitions per kidney for nonzero noise. It does not regenerate noise or use
the repo's fold-creation script. Use a separate output directory for each level.
At zero noise there are 59 evaluations; otherwise there are 295, still only
59 unique kidneys and 39 unique patients. All repetitions stay in the same split.

The fixed recipe is versioned `trusted_voxel_v6`:

- CT fixed, US moving; both images are trilinearly resampled onto a shared
  **2 mm isotropic grid** preserving CT orientation, origin and voxel-centre
  coverage, with zero outside acquisition support. This is our preprocessing
  choice to reduce runtime and memory, not the authors' registration recipe.
- Compose the supplied CT landmark back-transform with the supplied US-to-CT
  similarity initialization from landmarks 3, 4 and 5. Check it against the
  released CT landmarks in image coordinates. Preserve matrices, native image
  affines, physical landmarks and initialization SHA-256 in each row.
- Evaluation masks are binary, nearest-neighbour resampled annotations. Select
  the relevant CT kidney from the two largest connected components using its
  landmark centre. This affects evaluation labels only, never image cropping or
  the registration objective. No mesh conversion, closing or hole filling.
- The dataset supplies **no registration ROI masks**. Generated `*_valid` masks
  describe acquisition coverage. The released US NIfTIs contain a miniature
  3D render, rulers and text baked into the image canvas. Each volume also starts
  with several copies of a dense 2D preview frame before the reconstructed sweep.
  Preprocessing finds the largest nonzero-occupancy drop among the first 64 slice
  transitions and requires the occupancy after it to be below 25% of the previous
  slice. It preserves the original shape and affine but zeros this preview prefix.
  It then thresholds a maximum projection of only the real sweep at nonzero
  intensity, applies a 4-pixel binary opening, keeps the largest connected
  component, then closes and fills it with the same 4-pixel disk. A final
  3-pixel (0.9 mm native) dilation covers discretization at the fan boundary
  without reconnecting discarded display components. The resulting 2D fan
  support is extruded through the remaining sweep and zeros the other US
  graphics before resampling, and becomes `us_valid`. This is a dataset-cleaning
  choice rather than an ROI or part of the published TRUSTED protocol. Existing
  `dataset.use_masks` controls use of the
  generated support during registration. GT kidney masks remain separate
  `*_label_map` fields and never enter the support calculation or objective.
  Preparation fails if the derived support excludes a supplied landmark or any
  voxel of the US kidney mask.
- Images, support masks and evaluation masks are self-contained in the output.
  The script fails on inconsistent inputs or existing output directories.
  `COMPLETE.json` is written only after all pairs and JSONs are finished.

Dice and voxel-boundary distances are evaluated on this **prepared 2 mm CT
grid**, so downsampling affects these metrics as well as registration.
The authors use a native CT reference for mesh voxelization; our resampling
and voxel-mask evaluation are explicit protocol differences. TRE remains in
original US physical millimetres. Regenerate earlier preparations for the
current v6 metadata contract; the evaluator accepts only v6.

## JSONs and normal evaluation

`config/data/trusted.yaml` defaults to `dataset_metadata.json` and validation:

| Metadata file | Validation | Test | Training |
|---|---|---|---|
| `dataset_metadata.json` | Official fold 1: 12 kidneys / 7 patients | Folds 2--5: 47 kidneys / 32 patients | Empty |
| `dataset_full.json` | Empty | All 59 kidneys | Empty |
| `dataset_fold1.json` ... `dataset_fold5.json` | Empty | The named official fold | Other official folds |

Official fold sizes are 12, 10, 13, 12, 12. Kidney IDs are checked exactly against
the release README and the pinned author-code fold lists; patients never cross
fold boundaries. CT-only patients are excluded from paired registration.

Add these overrides to your usual registration command:

```text
data@eval.registration.data=trusted
eval.registration.dataset.split=val
```

For our held-out test set, change `split=test`. For an individual official fold:

```text
eval.registration.data.metadata.filename=dataset_fold1.json
eval.registration.dataset.split=test
```

For a prepared noise variant, override `eval.registration.data.root_dir`.
Each invocation handles only the requested split and writes ordinary per-case
`metrics/*.json` and `results.json`. The usual five visualization samples remain;
TRUSTED's Slicer scenes show image/mask overlays and an approximate CT-space
landmark obtained by locally inverting the pull field for visualization only.
The marker's inverse residual and reliability are shown in each state name.
Colors and summary tables still use the directly computed **US-space TRE**;
the CT-space connector length need not equal that TRE when initialization scales.
The numerical inversion never feeds into any reported benchmark metric.
Its limits and tolerances live under `visualization.slicer.landmark_inverse`.

## Metrics and statistical handoff

- **TRE:** only landmark 1, the reliably annotated internal renal-pelvis point,
  in original US physical millimetres. Apply the solver's CT-to-prepared-US pull
  field at CT landmark 1, then invert the *supplied similarity matrix* to return
  to original US coordinates. This never inverts the solver field. Scaling makes
  US-space TRE different from the authors' CT-space TRE. Keep all seven source
  landmarks as provenance; the other six are not averaged into reported TRE.
- **Dice:** overlap of the CT kidney label with the warped US label on the
  prepared 2 mm CT grid; zero for an empty warped prediction.
- **Mean surface distance:** equal mean of the two directed nearest distances
  between 6-neighbour voxel boundaries, with physical voxel spacing.
- **HD95:** maximum of the directed 95th percentiles, using NumPy's linear
  percentile convention. No mesh vertex sampling is involved.

All four have initial, final and signed improvement fields (positive means
better). Empty warped masks yield explicit null distance metrics and an empty
mask count; summary distances remain null rather than silently dropping cases.
TRE and Dice remain available. Summary SD is population SD across evaluations,
not a confidence interval. One-case summaries therefore have SD zero.

Per-case output retains patient/kidney ID, official fold, repetition, noise,
initialization hash, metric/solver, runtime and full-precision metrics. This is
enough to later average repetitions per kidney and compute fold means, inter-fold
SD, bootstrap CIs and paired method comparisons. Repetitions are not independent
patients. The custom 12/47 split is not the original five-fold protocol; its
confidence intervals must not be described as the paper's five-fold CIs.

## Validation

```bash
SCRATCH=/tmp WORK=/tmp pixi run python -m pytest tests/test_registration_trusted.py -q
```

This command exercises all 59 synthetic release pairs, exact folds, native
coordinate offsets, unequal voxel sizes and shapes, similarity scaling,
initialization repetitions, analytic mask distances, normal loader/evaluator
artifacts and a short affine solver run. Identity refinement is the mandatory
baseline: its initial/final metrics must match. Short ConvexAdam and ANTs SyN
runs also verify that prepared pairs use the existing solver interfaces.

The v6 cleanup was checked first on local `200R`, where it detects ten preview
slices. A cross-fold sample of ten further volumes detects 10--13 preview slices;
the first sweep slice has 11.0--14.7% of the preceding preview's occupancy. The
removed prefixes contain no supplied kidney-mask voxels or landmarks, and the
derived fan supports retain 100% of every sampled kidney mask and landmark. The
full conversion repeats these containment checks for all 59 volumes and fails on
any exception.
