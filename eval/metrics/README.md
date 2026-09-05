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
| `nmi` | `-(H(fixed) + H(moving)) / H(fixed,moving)` | unchanged MONAI Gaussian Parzen estimator plus project-owned entropy reduction |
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
uses MONAI's Gaussian soft assignments and applies the entropy ratio to their
joint and marginal distributions. This is a documented estimator choice,
**not numerical parity with NiftyReg or scikit-image's hard histogram**.
`entropy_epsilon` clamps the log arguments, avoiding undefined gradients at
zero-probability bins. An independent NumPy estimator and SciPy entropy check
the resulting score; finite differences check its gradient.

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

The continuous stage uses the full-image loss above. The discrete stage needs
one score per control cell and displacement, so the shared adapter evaluates
the same metric on patches centered at `index * spacing + spacing // 2`.
`local_cost.patch_size` controls support in **stage voxels**. Boundary patches
are cropped, and shifted validity masks exclude padding. Displacement signs
follow `enumerate_cost_volume`: candidate `d` samples moving at `x + spacing*d`.
Empty or constant patch channels contribute neutral costs (NCC/MI: 0,
NMI: -1, SRWCR: 1). Channels are averaged independently.

This is a literal, bounded-memory **reference implementation**, looping over
patches and candidates. It is suitable for numerical checks but has not been
optimized or benchmarked for whole-volume dataset sweeps. In particular,
local MI/NMI in the discrete stage is a deliberate local extension of their
global continuous objectives. The patch defaults (9 voxels for NCC/MI/NMI,
17 for SRWCR) are project choices, not published ConvexAdam defaults. Freeze
or tune them explicitly before final Table 1 comparisons. Upstream full-image
SRWCR itself can consume substantial histogram memory on large grids.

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

SCRATCH=/tmp WORK=/tmp pixi run python -m pytest -q tests/test_intensity_metrics.py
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
