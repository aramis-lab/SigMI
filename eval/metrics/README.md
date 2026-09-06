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

## ConvexAdam cost volumes

The continuous stage uses the full-image loss above. Displacement signs
follow `enumerate_cost_volume`: candidate `d` samples moving at `x + spacing*d`.
Channels are averaged independently.

All four intensity metrics now follow DeepMI's dense-cost construction:
score each native image voxel for a candidate displacement, then average the
valid local scores inside each non-overlapping solver control cell. Images
are not downsampled for this calculation, and costs receive no additional
control-grid box filtering. Empty cells receive the metric's neutral cost.

Mattes MI and NMI use `local_cost.patch_size: 9` windows around every voxel.
Boundary windows are cropped and histogram samples exclude invalid voxels.
Constant windows retain neutral costs (MI: 0, NMI: -1). Windows are gathered
in bounded batches (`local_cost.patch_batch_size: 2048`). Both use `vmap` on
MONAI's B-spline histogram estimator, preserving a separate intensity range
for every patch. Masked samples receive zero histogram weight; valid counts
normalize each histogram without grouping windows or synchronizing the CPU
for every batch. Empty and constant windows are skipped while preserving
their neutral cost and pooling support.

`local_cost.compile: true` fuses histogram arithmetic on CUDA and retains
PyTorch's eager precision casts. Batching and compilation affect execution,
not window sizes or estimator settings. The continuous loss still uses the
original uncompiled path. Unlike Gaussian fixed-bin memberships, B-spline
memberships depend on each window's intensity range, so neither metric can
reuse one full-image histogram representation for these local costs. This
local extension of the continuous global losses is our integration choice.

NCC computes MONAI's dense squared-NCC map (kernel size 3), averages supported
scores in `local_cost.patch_size: 9` windows, and then averages them into
control cells. Invalid NCC support is excluded and constant windows have
cost 0. The 9-voxel window defaults are our choice, not upstream defaults.

SRWCR scores a native cubic B-spline region around every image voxel.
`window_stride: 4` sets a **16-voxel-wide spatial support per axis**,
independently of control-grid spacing. Integer-centered sampling uses 17
taps with zero endpoint weights, so it does not enlarge that support.
Boundary and invalid voxels carry zero weight. Only regions with nonzero
mass enter the cell mean; an entirely empty cell has cost 1.

Like DeepMI's cost path, SRWCR caches full-image representations once per pair
and reuses them in both directions. These are the released code's soft
intensity-bin assignments (one global intensity range per image/channel),
plus their first two moments. Each displacement shifts moving assignments
and evaluates separable B-spline weighted sums across all regions together.
The local conditional-variance formula only needs zeroth/first moments per
source bin and a second target moment, so we avoid the full bins-by-bins
histogram. `local_cost.bin_chunk_size: 4` bounds temporary bin products and
changes execution batching only. Cached storage still scales with image size
and bin count; this is not constant-memory streaming.

The regional calculation retains upstream's normalization and stabilization
(`local_cost.epsilon: 1e-6`). It exposes **conditional regional costs** rather
than their globally weighted sum: each CA cell needs its own score, without
favoring regions with less overlap. On the original upstream sampling lattice,
weighting these scores by their region masses recovers the released scalar
loss. This is tested against upstream, and discrete scores are also checked
against independently formed full joint histograms. The continuous loss and
its custom backward still call the unchanged upstream implementation.

These wrappers implement `Metric`, not `EncodedMetric`: they can be used by
mapping-based registration but do not claim independent reusable feature
encodings for retrieval. The existing native ANTs solver does not optimize
arbitrary PyTorch metric losses; adding a FireANTs solver is separate work.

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
