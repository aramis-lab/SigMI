# Registration HPO contract

The runnable profiles live in `config/ablations/registration_hpo/`. Each of the
two datasets (`lumir` and `learn2reg_abdomen_mrct`) has these five profiles:

- ConvexAdam with DeepMI, MIND-SSC, or Anatomix
- LoCoR with LoCoR or DeepMI

Each profile selects its data, solver, metric, objective, and reusable
solver-metric search space directly; there is no separate
active/supported/enabled state.

## Validation and trial protocol

| Setting | Value | Reason |
| --- | --- | --- |
| sampler | HEBO | Same model-based optimizer used by the upstream LoCoR experiments. |
| search trials | 100 | Matches the improved LoCoR arXiv v2 HEBO protocol for every study. We do not grow the budget exponentially with dimension. |
| search seed | 1001 | Existing reproducible registration-HPO seed. |
| posterior candidates | 3 | Keeps candidate confirmation affordable after each 100-trial search. |
| posterior GP repeats | 50 | Upstream LoCoR posterior-mean ranking protocol. These are cheap model fits, not registrations. |
| validation repeat seeds | 1001, 1002, 1003 | Three full-validation confirmations per selected posterior candidate, using existing code only. |
| objective | mean validation Dice | `lumir_public_dice_mean` or `learn2reg_abdomen_mrct_dice_mean`; folding is recorded but is not an HPO constraint. |

Every profile defaults to `dataset_metadata_fold_0.json` and the complete `val`
split (`n_samples: null`). LuMIR has three category-aware folds with 9 annotated
validation pairs each. Abdomen has four folds with 2 validation pairs each.
Select another fold by overriding only
`eval.registration.data.metadata.filename=dataset_metadata_fold_<index>.json`.

The 100-trial search plus 3 candidates x 3 repeat seeds means 109 complete
validation evaluations per profile and fold. No trial evaluates a validation
subset.

## ConvexAdam solver space

This five-parameter block is shared by the three ConvexAdam metric profiles,
except that DeepMI uses narrower convex-grid ranges because its neural patch
lattice and final cost volume still scale with every candidate-control-point
pair. DeepMI encodes every unique patch center once and constructs candidate
costs from embedding-lattice slices, but the coupled-convex stage still consumes
the complete discrete cost volume.

| Parameter | Distribution | Source and decision |
| --- | --- | --- |
| `adam_grid_spacing` | integer uniform `[1,2]` | Anatomix Appendix A.2 endpoints. It controls tensor-grid resolution and therefore cannot be meaningfully continuous. |
| `lambda_weight` | log-uniform `[0.01,1]` | Shared across all ConvexAdam metrics. The completed searches favored weak diffusion regularization, including a DeepMI abdomen optimum at the former `0.1` lower bound, so the range moves one decade lower while retaining the upstream `1.0` reference. |
| `grid_spacing` | integer uniform `[2,6]`; DeepMI `[3,5]` | Anatomix Appendix A.2 supplies the shared range. DeepMI remains the runtime exception: the vectorized cost volume makes 3 feasible, both completed searches selected the former lower bound 4, and grid 2 remains prohibitively dense. |
| `displacement_half_width` | integer uniform `[1,5]`; DeepMI `[1,4]` | Anatomix Appendix A.2 exact integer range. It counts candidate control-point offsets. DeepMI excludes 5 because its enumerated candidate count would rise to 1,331 per grid point. |
| `deformation_learning_rate` | log-uniform `[0.1,2]` | Upstream Anatomix fixes Adam to `1.0` and marks it as a future hyperparameter. The range contains that reference and accommodates metric differences without the implausibly large control-grid steps produced by `10.0`. |

Both coupled-convex initialization and Adam refinement use the selected primary
metric (`solver.convex_stage_metric: null`). We keep original ConvexAdam's
coupled-convex update, its 80 Adam iterations, Adam betas/epsilon, inverse
consistency, and internal three-pass smoothing fixed. `final_smoothing: 0` means
there is no additional box filter on the final full-resolution displacement. It
is not searched because regularization and grid resolution already control field
smoothness, while adding another smoothing dimension would change the delivered
transform after optimization and has no support in the four-parameter Anatomix
HPO protocol.

## LoCoR solver space

This three-parameter block is identical for both LoCoR metric profiles.
Ranges are copied from
`third_party/locor-experiments/src/application/method.py`.

| Parameter | Distribution | Source and decision |
| --- | --- | --- |
| `regularization_weight` | log-uniform `[0.1,10000]` | Exact upstream LoCoR range; five decades are appropriate for a positive multiplicative similarity/regularization balance. |
| `affine_learning_rate` | log-uniform `[0.001,0.1]` | Exact upstream LoCoR affine-Adam range. Affine parameters have their own optimizer. |
| `base_dense_learning_rate` | log-uniform `[0.001,0.1]` | Exact upstream LoCoR dense-Adam base range. Fixed stage multipliers `4,4,2,2,1` remain part of the published five-stage schedule. |

The full upstream-like affine plus five dense stages remain fixed. Stage counts,
iterations, spacings, spline-grid sizes, and learning-rate multipliers are not
searched: upstream LoCoR treats these as one solver schedule and tunes the three
global solver values above.

## Metric-specific space

Only LoCoR exposes metric hyperparameters in the upstream experiments.

| Solver-metric | Additional parameter | Distribution | Source and decision |
| --- | --- | --- | --- |
| LoCoR + LoCoR | `feature_learning_rate` | log-uniform `[0.001,0.1]` | Exact upstream LoCoR feature-Adam range. This optimizer is separate from deformation Adam. |
| LoCoR + LoCoR | `window_std` | uniform `[0.35,4]` | Exact upstream LoCoR Gaussian-window search and distribution. |
| LoCoR + LoCoR | `n_features` | integer uniform `[1,5]` | Exact upstream LoCoR learned-basis count. |

The remaining metrics deliberately add no metric dimensions:

- **DeepMI:** fixed `32^3` patches, cosine score, jittered sliding window, and
  stride `[24,24,24]`, as agreed. In addition to the selected solver,
  `minimum_mask_fraction` is categorical in `{0, 0.1, 0.25}` so HPO can reject
  low-validity patches without changing stride handling.
- **Anatomix:** fixed published feature scale `0.1`, MIND radius/dilation `1/2`,
  loss scale `12`, network architecture, and `128^3` sliding-window extraction
  with overlap `0.8`. Upstream Anatomix searches solver parameters, not these
  feature settings. The published CT clip `[-450,450]` is retained for abdomen
  and disabled for MRI-only LuMIR.
- **MIND-SSC:** fixed radius/dilation `1/2`, loss scale `12`, and local-cost
  aggregation. Neither upstream LoCoR's MIND ablation nor Anatomix searches the
  descriptor settings.

This yields 5 dimensions for ConvexAdam with Anatomix/MIND-SSC, 6 for
ConvexAdam with DeepMI, 6 for LoCoR with LoCoR, and 4 for LoCoR with DeepMI.
Abdomen adds the mask dimension to every study, producing 6, 7, 7, and 5
dimensions respectively.

## Mask policy

LuMIR is always unmasked (`solver.use_masks: false`). Abdomen appends one
categorical parameter, `solver.use_masks in {false,true}`, to every reusable
solver-metric space, corresponding exactly to no ROI masks versus both provided
ROI masks.

For DeepMI, `metric.zero_outside_mask` interpolates the sampled
`solver.use_masks` value. This permits only the coherent states
`(use_masks=false, zero_outside_mask=false)` and
`(use_masks=true, zero_outside_mask=true)`. It prevents both mixed policies
without conditional-parameter code or changes to HEBO.
