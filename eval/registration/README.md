# Registration solver and metric interfaces

The [FireANTs SyN adapter](solvers/fireants_syn.md) adds symmetric midpoint
registration through the pinned upstream package. Select it with
`eval/registration/solver=fireants_syn`.

This package separates **how a deformation is optimized** from **how two
images are compared**:

- a solver owns the deformation model, grids, image filtering, stages,
  regularization, and optimization loop;
- a metric owns image-value preparation, the similarity representation, and
  similarity evaluation;
- the evaluator owns dataset iteration, construction, result validation,
  downstream registration evaluation, visualization, and export.

That is the intended boundary. The current implementation still has a few
cross-boundary responsibilities, which are listed below.

## Dataset masks and HPO targets

Each data config owns its registration mask policy through
`registration_integration.use_masks`. The registration config interpolates it
into `eval.registration.dataset.use_masks`, which all solvers read. This controls
whether supplied masks participate in optimization; evaluation label maps remain
separate. ANTs SyN still requires masks for its existing masked protocol.

HPO filters the composed search space before constructing its sampler. A target
path absent from the run configuration is warned about and excluded from trials,
candidate validation, and selected overrides. Explicit `null`, `false`, and zero
values are supplied keys and remain searchable; unresolved mandatory values fail.
The effective space is saved as `effective_search_space.yaml`. Filtered grid
searches use the smaller Cartesian grid. If no dimensions apply, one unchanged
configuration is evaluated, followed by the configured candidate-validation repeats.

## Runtime flow

`evaluator.py` constructs one metric and one solver from the registration
configuration and calls:

```python
solution = solver.register(metric=metric, sample=sample, sample_dir=sample_dir)
```

The solver then wraps the sample tensors as coordinate-aware mappings, asks the
metric to prepare and compare them, and returns the final deformation result.
The evaluator does not know the solver's stages or the metric's representation.

The common path is:

1. The evaluator builds the metric and solver.
2. The solver converts the fixed and moving tensors into mappings.
3. The solver asks the metric to prepare native image values or features,
   passing the solver's image filter and requested output grid explicitly.
4. The solver creates the deformation and warped-moving mappings.
5. The metric computes the similarity objective.
6. The solver combines similarity and deformation regularization, updates its
   state, and records history.
7. The evaluator validates and evaluates the returned displacement.

For each annotated case, the evaluator also runs the same dataset evaluation
with a zero displacement field and saves its primary score as
`identity_<metric>` in `metrics/<sample_id>.json` and `sample_metrics.csv`.
`results.json` reports `identity_<metric>_mean` and
`identity_<metric>_std` across annotated cases, using population standard
deviation. This describes the alignment after dataset preparation, before any
solver deformation. Dataset-specific `initial_*` values remain separate and
retain their own evaluation definitions. Cases without local annotations have
neither final nor identity quality scores.

`registration_runtime_seconds` measures each `solver.register(...)` call,
including device synchronization but excluding dataset loading and both quality
evaluations. The per-case times are saved beside the metrics; `results.json`
also reports their mean, population std, median, and total over all cases.

## Mapping contract

All solver-to-metric image arguments are `GridComposableMapping` instances.
They carry values, a physical coordinate system, and a validity mask. Metrics
must not receive bare image tensors through their public interface.

General mapping operations live in `mapping_utils.py`:

- `tensor_to_mapping`: wrap a project-format tensor and optional mask using its
  NIfTI voxel-to-world affine;
- `registration_sample_mapping`: wrap one fixed or moving registration sample
  tensor using that role's header geometry plus the solver's device and mask
  policy;
- `mapping_values_and_mask`: materialize values and the required mask;
- `sample_image_pair_and_masks` and `sample_image_pair_and_valid_mask`: sample
  fixed and warped-moving mappings on one grid with explicit channel policy;
- `mapping_from_values`: replace values while retaining a mapping's grid;
- `cast_mapping`, `downsample_mapping`, and `resample_mapping`: change dtype or
  sampling while retaining mapping semantics;
- `smooth_mapping`: mask-normalized Gaussian image smoothing on the native
  grid;
- `identity_mapping_filter`: the explicit no-filter operation used by solvers
  that do not smooth images;
- `inner_grid_coordinate_system` and `resample_with_derivative_magnitude`: shared
  grid and derivative helpers;
- `shift_with_zeros`: tensor translation used by regular-grid local costs.

Grid selection is solver-owned. A metric may transform values or features and
may resample to a solver-supplied `output_coordinate_system`, but it should not
choose a solver stage's geometry.

## Solver interface

`solvers/interface.py` contains only the behavior-free `RegistrationSolver`
ABC. It has one public method:

```python
register(metric, sample, sample_dir) -> dict
```

The solver currently owns:

- conversion of the dataset sample into mappings;
- whether supplied dataset masks participate in registration;
- image-pyramid and deformation-grid geometry;
- image filtering before similarity representation construction;
- initial, dense, or discrete stages;
- construction and application of transformations;
- deformation parameters and their optimizers;
- deformation regularization;
- iteration order, direction scheduling, and history;
- selection of solver-stage visualization directories, using the lightweight
  artifact-path helper in `artifact_utils.py`;
- conversion to the evaluator's final tensor convention.

Solver stages read the Hydra solver and stage configs directly. MultiResSVF does
not repackage those values into a second parameter-object hierarchy.

The returned dictionary must contain:

| Key | Current contract |
| --- | --- |
| `affine` | the sample's initial affine tensor |
| `displacement` | CPU `float32`, shape `(3, x, y, z)`, in evaluator/export convention |
| `warped_moving` | final warped moving tensor on the fixed grid |
| `history` | non-empty rows containing at least `step`, `stage`, `stage_step`, and `loss` |
| `debug_warped` | optional snapshots containing `step`, `warped_moving`, and `displacement` |

### Current solvers

| Responsibility | MultiResSVF solver | ConvexAdam solver |
| --- | --- | --- |
| Input mapping | native fixed and moving world-coordinate mappings, then stage-specific device casts | native mappings padded with header origins preserved, then moving data materialized on the fixed grid |
| Mask policy | uses masks only when `dataset.use_masks` is true; enabled masks are required | uses available masks when `dataset.use_masks` is true |
| Metric preparation | `preprocess` at each stage with LoCoR Gaussian filtering and the stage grid | `preprocess` once with the identity filter on the native padded grid |
| Initialization | initial affine and symmetric deformation models | metric cost volume, coupled-convex refinement, optional inverse consistency |
| Continuous deformation | configurable affine or rigid initial stage followed by spline/SVF dense stages | low-resolution displacement optimized with Adam |
| Regularization | bending energy in dense stages | diffusion regularization during Adam |
| Deformation smoothing | spline/SVF representation | configured Adam and final displacement smoothing |
| Direction policy | uses `metric.is_symmetric` and solver bidirectional policy | forward cost volume, plus reverse volume for inverse consistency |
| Optional second metric | no | `solver.convex_stage_metric` may initialize another primary metric |

Both image and deformation smoothing are solver operations. They remain
distinct: MultiResSVF's Gaussian image filtering prepares a pyramid level, while
the deformation-smoothing settings act on transformation parameters or fields.

`ANTsSyNSolver` reproduces the ANTs protocol in Anatomix Appendix B.4. It calls
the compiled `antsRegistration` entrypoint through ANTsPy without a subprocess.
The baseline arm applies one Mattes mutual-information metric to the raw input
volumes. Feature arms apply one MeanSquares metric per prepared feature channel.
All arms share the paper's deformable-only SyN transform, masks, iterations,
pyramid, and interpolation settings. The returned LPS physical warp is converted
to the evaluator's XYZ moving-voxel displacement convention. The modular
metric's own loss is diagnostic and is evaluated only for the initial and final
history rows.

## Metric interface

`../metrics/interface.py` contains the behavior-free shared `Metric`
ABC. Concrete metrics implement its lifecycle, including stateless no-ops.
The four scalar intensity metrics share preprocessing and lifecycle handling
through `../metrics/intensity.py`; their upstream calls and loss reductions
live in the individual wrappers. See [their contracts and provenance](../metrics/README.md).

| Member | Responsibility | Current callers |
| --- | --- | --- |
| `name` | stable result/configuration name | evaluator and logs |
| `is_symmetric` | whether exchanging fixed and moving preserves the objective | LoCoR direction scheduling |
| `channel_mode` | select the first input channel or all channels | common metric sampling |
| `preprocess_spatial_multiple` | required input-grid divisibility before preprocessing | ConvexAdam input padding |
| `preprocess(image, role, mapping_filter, output_coordinate_system=None)` | apply the required solver filter at the metric-specific semantic insertion point, convert values to the metric representation, and optionally use the solver grid | both solvers |
| `initialize_pair(fixed, moving)` | reset or build pair-specific metric state | both solvers |
| `maybe_fit_for_fixed_deformation(fixed, moving)` | optionally fit metric state before deformation search while the deformation stays fixed | ConvexAdam discrete initialization |
| `initialize_fixed_cache(fixed, cache_key)` | cache fixed-side state for repeated continuous loss calls | both solvers |
| `cost_volume(...)` | score all discrete displacement candidates | ConvexAdam initialization |
| `loss(fixed, warped_moving, ...)` | return the scalar similarity loss | both solvers and final evaluation |
| `optimizers()` | construct optimizers for metric-owned trainable state | both continuous optimizers |

Regular-grid discrete search is part of the metric contract because every
current metric supports it:

- `enumerate_cost_volume(...)` is an explicit helper used by SigMI and LoCoR;
- `spatial_feature_ssd_cost_volume(...)` keeps the optimized upstream
  correlation path used explicitly by SSD, MIND-SSC, and Anatomix.

Metric preparation owns value semantics: normalization, clipping, descriptor
extraction, metric-intrinsic intensity/edge construction, and the semantic
insertion point for a solver-supplied mapping filter. The filter itself, its
parameters, and the requested output coordinate system are solver-owned.
Keeping the filter callback inside the single preprocessing call preserves
upstream order without giving metrics image-pyramid policy.

### Current metrics

| Metric | Prepared representation | Symmetry | Metric-owned training during registration | Regular-grid cost volume | Solver filter insertion point |
| --- | --- | --- | --- | --- | --- |
| SSD | min-max-normalized image channels | symmetric | none | upstream-style pooled SSD correlation | after normalization |
| MIND-SSC | MIND-SSC descriptors, including masked-image filling | symmetric | none | upstream-style pooled descriptor SSD correlation | before descriptor extraction |
| Anatomix | scaled Anatomix U-Net features concatenated with MIND-SSC | symmetric | none | upstream-style pooled descriptor SSD correlation | before feature extraction |
| SigMI | min-max-normalized single-channel images; regularly strided local descriptors are metric-internal | symmetric | none | dense valid-window mean PMI padded onto the full solver control grid | after normalization and before loss-time descriptor extraction; descriptors are masked afterward |
| LoCoR | normalized intensity and derivative-magnitude channels | asymmetric | two directional feature extractors | local least-squares scores over candidates | after normalization and before derivative construction |
| Local NCC | normalized intensity channels | symmetric | none | dense local NCC scores averaged into control cells | after normalization |
| Mattes MI | normalized intensity channels | asymmetric estimator | none | dense window MI averaged into control cells | after normalization |
| NMI | normalized intensity channels | symmetric | none | dense window NMI averaged into control cells | after normalization |
| SRWCR | normalized intensity channels | asymmetric | none | dense 16-voxel-wide B-spline regions averaged into control cells; cached soft bins | after normalization |

SigMI never changes the solver's deformation grid. For coupled-convex
initialization it encodes the fixed and moving images densely once, scores the
compact valid descriptor lattice, and pads those costs back onto the complete
control grid. During continuous optimization it uses the configured descriptor
stride, caches the fixed descriptors, and re-encodes the newly warped moving
image for every loss call; descriptors are therefore never deformed directly.

The MultiResSVF solver supplies mask-normalized Gaussian filtering at every image
stage, with the upstream truncation configured by
`solver.image_smoothing_truncate`. ConvexAdam always supplies the identity
filter, including when its metric is Anatomix or LoCoR, and therefore performs
no pure-image smoothing. Its `adam_smoothing_*` and `final_smoothing*` settings
smooth only the displacement field.

When a stage visualization directory is supplied, LoCoR writes its active
window count to `sampling.json`. This representation-specific diagnostic is not
part of the common loss or solver-result contracts.

## Configuration ownership

Registration evaluation code reads only `eval.registration` configuration.
Within that tree:

- `solver.*` should describe deformation search, image filtering, stages,
  grids, regularization, iteration counts, and solver policy;
- `metric.*` should describe input-value preparation, representation, local
  similarity construction, learned similarity state, and metric sampling;
- `dataset`, `evaluation`, `visualization`, and `exports` belong to the
  evaluator rather than either interface.

`solver.convex_stage_metric` is intentionally nested under the ConvexAdam
solver because selecting a separate metric for discrete initialization is a
solver-stage decision. The referenced metric configuration itself remains a
normal metric configuration.

## Remaining inconsistencies and boundary debt

1. **Metric optimizer construction remains metric-owned.** Solvers own the
   optimization loops, including zeroing gradients, backward calls, and optimizer
   steps, while `metric.optimizers()` constructs optimizers for learned metric
   state.

2. **Checkpoint ownership differs by learned metric.** SigMI metric names
   request the externally prepared evaluation model in `eval/model.py`, while
   Anatomix loads its own configured checkpoint inside the metric. Evaluation
   model loading checks only the primary metric name, so a SigMI secondary
   `solver.convex_stage_metric` cannot request that model independently.

3. **Generic helpers depend on solver-named upstream modules.**
    `mapping_utils.smooth_mapping` imports `GaussianSampler` from
    `locor_upstream`, and `spatial_feature_ssd_cost_volume` imports the optimized
    correlation primitive from `convex_adam_upstream`. Composable Mapping does
    not currently expose a Gaussian sampler, so the provenance-preserving import
    remains. The numerical operations are in the right conceptual layer, but
    their module dependencies still name specific implementation families.

4. **Metric evaluation can perform artifact I/O.** Solvers create
    stage-specific visualization directories and pass them into `loss`, while
    LoCoR may write metric diagnostics during that loss call. A callback or
    diagnostics object would separate scoring from artifact orchestration more
    clearly.

## Adding an implementation

For a new metric:

1. Implement the full `Metric` ABC, including the exact
   preprocessing order and explicit no-op lifecycle methods.
2. Set `name`, `is_symmetric`, and the channel policy.
3. Add pair state, fixed caching, or trainable metric state only when required.
4. Implement `cost_volume` using either the enumerated or spatial-feature SSD
   helper.
5. Put all important metric behavior in the metric Hydra config and register it
   in `../metrics/factory.py`; keep filtering parameters in solver config.

For a new solver:

1. Accept coordinate-aware mappings at every metric call.
2. Supply stage spacing and coordinates without encoding metric-specific value
   transformations.
3. Keep deformation construction, warping, regularization, and history inside
   the solver.
4. Return the complete evaluator solution dictionary above.
5. Put all important deformation-search behavior in the solver Hydra config
   and register it in `solvers/factory.py`.
