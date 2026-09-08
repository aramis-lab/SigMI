# Shared intensity metrics

Table 1's additional metrics are selected through the existing Hydra group:

```bash
pixi run python eval_registration.py 'eval/metric@eval.registration.metric=local_ncc'
pixi run python eval_registration.py 'eval/metric@eval.registration.metric=mattes_mi'
pixi run python eval_registration.py 'eval/metric@eval.registration.metric=nmi'
pixi run python eval_registration.py 'eval/metric@eval.registration.metric=srwcr'
```

These are metric-selection examples; choose the dataset and solver overrides
for the intended experiment as usual. They require no learned checkpoint.

| Selector | Loss minimized | Source |
| --- | --- | --- |
| `local_ncc` | negative mean squared local NCC | unchanged MONAI loss |
| `mattes_mi` | negative global Mattes-style MI | unchanged MONAI B-spline loss |
| `nmi` | `-(H(fixed) + H(moving)) / H(fixed,moving)` | MONAI Mattes B-spline histogram with Studholme's NMI normalization |
| `srwcr` | spatially region-weighted unexplained variance | unchanged LoCoR authors' released SRWCR baseline |

MONAI functions are imported directly from `monai.losses`, using the existing
`monai-weekly==1.6.dev2612` pin in `pixi.toml` and `pixi.lock`. No MONAI source
is vendored. NCC uses `LocalNormalizedCrossCorrelationLoss`; Mattes MI uses
`GlobalMutualInformationLoss(kernel_type="b-spline")`, with cubic moving and
boxcar fixed kernels. This follows MONAI's estimator and derivatives, not a
claim of exact ITK numerical parity. Constant Mattes support is rejected
because this version's B-spline implementation divides by the intensity range.
See [SRWCR provenance](srwcr_upstream/README.md) for its copied source revision,
original paths, license, upstream limitations, and SHA-256 hash.

## NMI estimator choice

The entropy ratio is Studholme's imaging NMI, not the clustering definition
`MI / mean(H)`. [NiftyReg](https://github.com/KCL-BMEIS/niftyreg) implements
imaging NMI in native C++/CUDA (`reg-lib/cpu/_reg_nmi.cpp`). We inspected the
ignored clone at `cd5440fdbcc5becdd8572165470f4e031522163b`. Its histogram and
deformation-gradient machinery cannot be used as a drop-in PyTorch loss.
[scikit-image](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.normalized_mutual_information)
also implements the same entropy normalization with a hard histogram, without
autograd. To retain differentiation through our existing solvers, `nmi.py`
uses the same MONAI B-spline soft assignments as Mattes MI and applies the entropy ratio to their
joint and marginal distributions. This is a documented estimator choice,
**not numerical parity with NiftyReg or scikit-image's hard histogram**.
`entropy_epsilon` clamps the log arguments, avoiding undefined gradients at
zero-probability bins. SciPy entropy independently checks the score from MONAI histograms; finite differences check its gradient.

Both MI and NMI use 23 bins, cubic moving and boxcar fixed kernels, and the
same local window defaults. Both estimators are direction-dependent. MI keeps
MONAI's probability-ratio smoothing; NMI uses its configured entropy log floor.

## Mapping, masks, and channels

All four wrappers min-max normalize image values before the solver's filter,
following the existing SSD preprocessing contract. The solver owns image
resampling and spatial scale. Values remain in explicit XYZ order.
`channel_mode: first` is the default; `all` averages independent channel losses,
without treating multiple channels as a single joint intensity distribution.

MI and NMI gather only the valid fixed/moving intersection into their
histograms. SRWCR passes that mask to upstream unchanged. Local NCC retains
only windows whose in-image support is entirely valid; outside-image zero
padding remains MONAI's convention. A call with no image overlap raises
`EmptyMetricOverlapError`. NCC returns zero if overlap exists but no full
window is supported. These policies are explicit adapter behavior.

## Offset-cost volume for the ConvexAdam convex stage

For NCC, Mattes MI, NMI and SRWCR, one comparison is made per control cell
and candidate offset. A cell contains q consecutive native voxel centers per
axis. If a voxel window has width w, the union has width w+q-1. Cell k uses
[k*q-floor(w/2), (k+1)*q+w-1-floor(w/2)) per axis, clipped at image boundaries.
For even w this explicitly assigns the extra halo voxel to the lower side.
Only jointly valid fixed/moving voxel pairs contribute. Channels are scored
independently and then averaged. There is no averaging of per-voxel metric
scores or subsequent cost pooling in these four adapters.

* NCC: one negative squared correlation over the union, using MONAI's
  numerator smoothing and variance floors. Five summed moments and the valid
  sample count replace the dense 3-cubed NCC map in this discrete stage.
* Mattes MI/NMI: one joint histogram over the union, retaining separate
  image-wide intensity ranges and MONAI boxcar-fixed/cubic-moving memberships.
  MI uses its usual log-ratio reduction; NMI uses the Studholme entropy ratio.
  Joint-bin batches bound execution memory; they do not alter the objective.
* SRWCR: one global regional correlation ratio over the union with uniform
  spatial weights, using the upstream B-spline intensity memberships and
  target-bin centers. Its sufficient-moment reduction equals an explicit
  normalized joint histogram. Each union is normalized independently,
  including upstream-style epsilon terms; there is no cross-cell mass
  normalization. This replaces spatial B-spline weighting in the cost volume.

The same union rule applies to every image-based metric: w=17 for
NCC/MI/NMI and w=4*window_stride=16 for SRWCR. No extra inner-kernel
halo is added for NCC or any other metric.
Separable reductions stride by q at each axis, yielding control-grid-sized
histograms/moments directly rather than dense local histograms. Empty unions
receive neutral costs (NCC/MI: 0, NMI: -1, SRWCR: 1). NCC/MI/NMI also assign
neutral costs to constant-intensity unions, as before.

DeepMI and descriptor metrics are unchanged, as are all continuous
differentiable losses and the metric interface. In particular, continuous NCC
still uses its native local kernel and continuous SRWCR retains its upstream
spatial B-spline weighting. Previous dense-cost sanity runs evaluate a
different discrete objective and must be labeled accordingly.

## Reproduce validation

The standalone checker requires no pytest or dataset. It calls the installed
MONAI losses directly for reference and checks the separately supplied SRWCR
source against its pinned byte hash before execution:

```bash
SCRATCH=/tmp WORK=/tmp pixi run python -m eval.metrics.upstream_parity \
  --srwcr-source third_party/srwcr-baseline-main/src/srwcr_baseline/local_least_squares_error.py

SCRATCH=/tmp WORK=/tmp pixi run python -m pytest -q tests/test_intensity_metrics.py tests/test_srwcr_cost_volume.py
```

To obtain the SRWCR reference independently, clone locor-experiments at
the revision listed in its provenance README, and extract
`devenv/srwcr-baseline.zip`. The production imports and ordinary tests never
depend on `third_party/`; only the standalone independent-source check needs
those reference files. The checker accepts paths anywhere on disk.

On CPU float32 with deterministic non-cubic synthetic volumes, NCC, Mattes MI,
and SRWCR produced identical scalar losses and moving-image gradients to the
installed MONAI functions and separately loaded SRWCR source, respectively
(maximum absolute errors zero). NMI's score
differed from independent NumPy/SciPy by approximately `5.5e-8`.
The focused tests include masks, channels, finite-difference NMI gradients,
Hydra composition, axis-specific discrete displacements, and one affine/dense
MultiResSVF step plus a short ConvexAdam run for every new metric. CPU
ConvexAdam tests explicitly use `solver.dtype=float32` because the usual
float16 profile targets CUDA.
