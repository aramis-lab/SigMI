# Registration HPO contract

The runnable profiles live in `config/ablations/registration_hpo/`. Each of the
two segmentation datasets (`lumir` and `learn2reg_abdomen_mrct`) has these five
profiles:

- ConvexAdam with DeepMI, MIND-SSC, or Anatomix
- LoCoR with LoCoR or DeepMI

ReMIND2Reg has MultiResSVF profiles for LoCoR and DeepMI. These use the
ReMIND submission schedule: rigid initialization and diffusion regularization.
CuRIOUS2018 has the four combinations used by the fold-0 sanity run:
ConvexAdam with MIND-SSC or DeepMI, and MultiResSVF with LoCoR or DeepMI. These
profiles inherit the ReMIND solver and metric defaults.

Each profile selects its data, solver, metric, objective, and reusable
solver-metric search space directly; there is no separate
active/supported/enabled state.

## Validation and trial protocol

| Setting | Value | Reason |
| --- | --- | --- |
| sampler | HEBO | Same model-based optimizer used by the upstream LoCoR experiments. |
| search trials | 50 | Shared affordable budget for every registration study. We do not grow the budget exponentially with dimension. |
| search seed | 1001 | Existing reproducible registration-HPO seed. |
| posterior candidates | 3 | Keeps candidate confirmation affordable after each 50-trial search. |
| posterior GP repeats | 50 | Upstream LoCoR posterior-mean ranking protocol. These are cheap model fits, not registrations. |
| validation repeat seeds | 1001, 1002, 1003 | Three full-validation confirmations per selected posterior candidate, using existing code only. |
| objective | task validation metric | Mean Dice for LuMIR/abdomen; mean TRE for ReMIND2Reg/CuRIOUS2018. Folding is recorded but is not an HPO constraint. |

Every profile defaults to `dataset_metadata_fold_0.json` and the complete `val`
split (`n_samples: null`). LuMIR has three category-aware folds with 9 annotated
validation pairs each. Abdomen has four folds with 2 validation pairs each.
CuRIOUS2018 has four folds with 2 validation cases each and minimizes its
case-mean TRE in millimetres.
Select another fold by overriding only
`eval.registration.data.metadata.filename=dataset_metadata_fold_<index>.json`.

The 50-trial search plus 3 candidates x 3 repeat seeds means 59 complete
validation evaluations per profile and fold. No trial evaluates a validation
subset.

## ConvexAdam solver space

This five-parameter block is identical for every ConvexAdam metric profile.
During discrete initialization DeepMI encodes each complete image into a dense
valid descriptor volume once, pads its local costs to the full control grid,
and supplies that complete cost volume to the coupled-convex stage. Adam
subsequently deforms images and re-encodes the warped moving image for each loss
evaluation.

| Parameter | Distribution | Source and decision |
| --- | --- | --- |
| `adam_grid_spacing` | integer uniform `[1,2]` | Anatomix Appendix A.2 endpoints. It controls tensor-grid resolution and therefore cannot be meaningfully continuous. |
| `lambda_weight` | log-uniform `[0.01,2]` | Shared across all ConvexAdam metrics. The lower bound retains weak-regularization values favored by completed searches; the upper bound contains the upstream and current default `1.25`. |
| `grid_spacing` | integer uniform `[2,6]` | Anatomix Appendix A.2 exact integer range. The fully convolutional DeepMI implementation makes the complete dense control-grid range feasible for every metric. |
| `displacement_half_width` | integer uniform `[1,6]` | Extends the Anatomix Appendix A.2 range by one to include the ReMIND baseline default `6`. It counts candidate control-point offsets. |
| `deformation_learning_rate` | log-uniform `[0.01,10]` | Shared completed-study range. It contains the upstream fixed value `1.0` and both boundaries selected by earlier studies. |

Both coupled-convex initialization and Adam refinement use the selected primary
metric (`solver.convex_stage_metric: null`). We keep original ConvexAdam's
coupled-convex update, its 80 Adam iterations, Adam betas/epsilon, inverse
consistency, and internal three-pass smoothing fixed. `final_smoothing: 0` means
there is no additional box filter on the final full-resolution displacement. It
is not searched because regularization and grid resolution already control field
smoothness, while adding another smoothing dimension would change the delivered
transform after optimization and has no support in the four-parameter Anatomix
HPO protocol.

## MultiResSVF solver space

This three-parameter block is identical for both MultiResSVF solver profiles.
Ranges are copied from
`third_party/locor-experiments/src/application/method.py`.

| Parameter | Distribution | Source and decision |
| --- | --- | --- |
| `regularization_weight` | log-uniform `[0.1,10000]` | Upstream LoCoR range; five decades cover both the bending-energy default (`400`) and ReMIND diffusion default (`100`). The solver profile fixes the stage weighting semantics. |
| `initial_transformation_learning_rate` | log-uniform `[0.001,0.1]` | Upstream LoCoR transformation-Adam range. It tunes the affine initialization in the standard profile and rigid initialization in the ReMIND profile. |
| `base_dense_learning_rate` | log-uniform `[0.001,0.1]` | Exact upstream LoCoR dense-Adam base range. Fixed stage multipliers `4,4,2,2,1` remain part of the published five-stage schedule. |

The standard profile keeps the upstream-like affine plus five dense stages,
bending energy, and spacing-squared regularization scaling. The ReMIND profile
keeps its rigid plus two-dense-stage schedule and absolute diffusion weights;
the searched base regularization weight is multiplied by fixed stage factors
`1.0` and `0.5`, reproducing the submitted `100` and `50` defaults. Stage counts,
iterations, transformation type, regularizer, spacings, spline-grid sizes, and
learning-rate or regularization multipliers are not searched. The three search
dimensions tune the selected fixed solver schedule.

## Metric-specific space

LoCoR exposes its upstream metric parameters, while DeepMI searches the spacing
of its exact local descriptor lattice.

| Solver-metric | Additional parameter | Distribution | Source and decision |
| --- | --- | --- | --- |
| LoCoR + LoCoR | `feature_learning_rate` | log-uniform `[0.001,0.1]` | Exact upstream LoCoR feature-Adam range. This optimizer is separate from deformation Adam. |
| LoCoR + LoCoR | `window_std` | uniform `[0.35,4]` | Exact upstream LoCoR Gaussian-window search and distribution. |
| LoCoR + LoCoR | `n_features` | integer uniform `[1,5]` | Exact upstream LoCoR learned-basis count. |
| ConvexAdam/LoCoR + DeepMI | `stride` | integer uniform `[1,8]` | Every positive integer is valid. It spaces 33-cubed local descriptors without changing their receptive field; ConvexAdam initialization remains dense. |

The remaining metrics deliberately add no metric dimensions:

- **Anatomix:** fixed published feature scale `0.1`, MIND radius/dilation `1/2`,
  loss scale `12`, network architecture, and `128^3` sliding-window extraction
  with overlap `0.8`. Upstream Anatomix searches solver parameters, not these
  feature settings. The published CT clip `[-450,450]` is retained for abdomen
  and disabled for MRI-only LuMIR.
- **MIND-SSC:** fixed loss scale and local-cost aggregation. The generic profile
  uses radius/dilation `1/2`; CuRIOUS2018 inherits ReMIND's `3/3`. Neither
  upstream LoCoR's MIND ablation nor Anatomix searches these descriptor settings.

This yields 5 dimensions for ConvexAdam with Anatomix/MIND-SSC, 6 for
ConvexAdam with DeepMI or LoCoR with LoCoR, and 4 for LoCoR with DeepMI.
Abdomen adds the mask dimension to every study, producing 6, 7, and 5
dimensions respectively.

Contract tests resolve every searched path and assert that its composed default
is inside the declared distribution. Fixed parameters are intentionally not
search dimensions; they keep the selected baseline profile's value.

## Mask policy

LuMIR is always unmasked (`solver.use_masks: false`). Abdomen, ReMIND2Reg, and
CuRIOUS2018 append one categorical parameter,
`solver.use_masks in {false,true}`, to every available study. This compares no
masks against the masks supplied by the dataset's common mask machinery.
ReMIND2Reg and CuRIOUS2018 derive the modality masks with `pooled_nonzero`; no
metric-specific intensity-zeroing switch is used.
