# Upstream registration parity checks

This directory contains small executable experiments supporting the claim that
SigMI's modular registration components reproduce the original implementations.
They compare internal optimization state, not only a final registration score.

The checks are deliberately ordinary Python programs. They do not import
`pytest`, do not use `tests/`, and do not rely on the developer-only
`third_party/` directory. Each program exits non-zero when a comparison fails and
writes a machine-readable JSON report under `results/`.

## Upstream revisions

| Component | Repository | Commit used by SigMI | Status |
| --- | --- | --- | --- |
| LoCoR | [`honkamj/locor`](https://github.com/honkamj/locor) | `d1b67058ba5e54d09283bb31b9d12d058881188f` | checked here |
| ConvexAdam | [`multimodallearning/convexAdam`](https://github.com/multimodallearning/convexAdam) | `b229e52e44b114e2040a503334c92269750c16b2` | checked here |
| Anatomix | [`neel-dey/anatomix`](https://github.com/neel-dey/anatomix) | `a29b8a8e17b8667554014cf6003520587ef4af6f` | checked here |

The full hashes are asserted at runtime. A checkout at another revision is an
error rather than an undocumented comparison against moving upstream code.

## Setup

Use the normal SigMI runtime environment. No dataset or testing framework is
needed. In the development checkout this is:

```bash
pixi install
```

The development environment may happen to contain `pytest`; these programs do
not import it and continue to work when it is absent from the release environment.

Clone the three source repositories beside the checks and detach them at the
documented commits:

```bash
git clone --filter=blob:none https://github.com/honkamj/locor.git eval/registration/upstream_parity/.upstream/locor
git -C eval/registration/upstream_parity/.upstream/locor checkout --detach d1b67058ba5e54d09283bb31b9d12d058881188f

git clone --filter=blob:none https://github.com/multimodallearning/convexAdam.git eval/registration/upstream_parity/.upstream/convexAdam
git -C eval/registration/upstream_parity/.upstream/convexAdam checkout --detach b229e52e44b114e2040a503334c92269750c16b2

git clone --filter=blob:none https://github.com/neel-dey/anatomix.git eval/registration/upstream_parity/.upstream/anatomix
git -C eval/registration/upstream_parity/.upstream/anatomix checkout --detach a29b8a8e17b8667554014cf6003520587ef4af6f
```

The Anatomix clone contains its published 23 MB `anatomix.pth` checkpoint; its
SHA-256 digest is checked before execution, so there is no separate model or Hub
download. The clones and generated reports are ignored by Git. The upstream
projects are loaded directly from their source trees and are not installed into
the environment. This keeps the check isolated and makes accidental comparison
against another installed package impossible.

All reference runs use CPU float32. That is the most portable deterministic path
across an Apple-silicon laptop and a Linux workstation. The synthetic volumes are
at most `16 x 16 x 16`, so there are no original datasets or additional
checkpoints to download and no GPU is required. Anatomix retains its published
`128 x 128 x 128` sliding-window input, with MONAI padding the small fixture for
one inference window. The complete default check is intended to take roughly
60--120 seconds on a 16 GB M2 Mac after environment setup.

## What is checked

### Source snapshots

SigMI keeps only the small dependency closure needed at runtime under
`eval/registration/locor_upstream/` and
`eval/registration/convex_adam_upstream/`, plus the network definition under
`eval/registration/anatomix_upstream/`. The source check proves that every
declared upstream source snapshot is byte-for-byte identical to the file at the
pinned revision. SigMI-owned package markers and READMEs are not treated as
upstream snapshots:

```bash
pixi run python -m eval.registration.upstream_parity.source_snapshots
```

This separates two claims cleanly: copied numerical primitives are unchanged,
and the modular orchestration around those primitives is behaviorally equal.

### LoCoR metric and MultiResSVF solver

```bash
pixi run python -m eval.registration.upstream_parity.locor
```

The program constructs a deterministic asymmetric pair of smooth 3D blobs in
memory and runs two cases:

1. `affine`: feature learning and the full affine transformation model for two
   iterations on a `10 x 10 x 10` pair.
2. `affine_dense`: the same affine stage followed by one cubic-spline SVF stage,
   with scaling-and-squaring and bending-energy regularization, on a
   `16 x 16 x 16` pair.

For every affine and dense iteration it compares all trainable transformation
and feature-extractor parameters, both Adam moment tensors, and Adam step
counters. It then compares the final forward and inverse voxel-deformation
fields. Equality of the moment state is useful evidence that the two pipelines
saw the same gradients at every optimization step, rather than merely converging
to similar final fields.

The small local-regression window is chosen so upstream and modular sampling
lattices have the same finite field of view without a dataset-specific crop. It
still exercises LoCoR normalization, smoothed intensity and derivative channels,
learned local basis functions, Gaussian local least squares, bidirectional
optimization, affine composition, and dense regularization.

Run either arm independently with:

```bash
pixi run python -m eval.registration.upstream_parity.locor --case affine
pixi run python -m eval.registration.upstream_parity.locor --case affine_dense
```

### ConvexAdam with MIND-SSC

```bash
pixi run python -m eval.registration.upstream_parity.convex_adam
```

The program uses a seeded `12 x 12 x 12` texture and runs a one-voxel translation
plus an identity control. In both cases it compares, in pipeline order:

1. fixed and moving MIND-SSC descriptors;
2. forward and reverse SSD cost volumes and their exact discrete argmins;
3. forward and reverse coupled-convex displacement fields;
4. both fields returned by 15 inverse-consistency iterations;
5. the displacement parameter, both Adam moments, and the step counter before
   optimization and after every Adam iteration;
6. the final full-resolution displacement in SigMI's public output convention.

The translated texture is the non-trivial equality check. The identity arm is a
separate invariant check that catches coordinate-order, interpolation, or
zero-displacement bias mistakes that can be hidden by a shifted example.

Run one arm or a longer Adam trace with:

```bash
pixi run python -m eval.registration.upstream_parity.convex_adam --case translation
pixi run python -m eval.registration.upstream_parity.convex_adam --case identity --iterations 5
```

### Anatomix with ConvexAdam

```bash
pixi run python -m eval.registration.upstream_parity.anatomix
```

The program uses an unclipped fixed image and a shifted, rescaled moving
image on a `16 x 16 x 16` output grid. It loads the original model and pinned
checkpoint independently on both sides and retains upstream's published
`128 x 128 x 128` MONAI inference window. It compares:

1. min-max-normalized learned network features;
2. MIND-SSC channels and the scaled 28-channel concatenated representation;
3. masked nearest-fill MIND-SSC and masked learned-feature concatenation;
4. forward and reverse SSD cost volumes and exact argmins;
5. coupled-convex and inverse-consistency fields;
6. Adam parameters, moments, and counters after every iteration;
7. the final full-resolution displacement.

Upstream Anatomix hardcodes CUDA and half precision around otherwise portable
operations. The reference arm maps `.cuda()` to CPU and `.half()` to float32 so
the same original functions run on a Mac; both sides therefore execute CPU
float32. It also stubs the unused `huggingface_hub` import and asserts that no Hub
download occurs.

Anatomix's original fork accumulates coupled-convex penalties into its SSD
tensor in place. Production registration fixes this bug by using the standard
non-accumulating ConvexAdam update for every dataset and metric. This historical
parity check alone substitutes a private legacy implementation into the modular
arm to reproduce the unmodified upstream release. Its solver parity result is
therefore a legacy reproduction, not validation of the corrected production
solver; the ConvexAdam check validates that solver.

The checkpoint required by this check is:

```text
model-weights/anatomix.pth
SHA-256 1365d7b6e44d3d9b8b5e69f1b04dba1d6dd74920ae432aa4e53632f217aad1b9
```

## Run everything and inspect results

```bash
pixi run python -m eval.registration.upstream_parity.run_all
```

Successful runs print a compact pass summary and create detailed JSON reports:

```text
eval/registration/upstream_parity/results/convex_adam.json
eval/registration/upstream_parity/results/locor.json
eval/registration/upstream_parity/results/anatomix.json
```

The top-level `passed` field is the result suitable for an automated release
check. Every row also records tensor shape and maximum and mean absolute error:

```bash
python -c 'import json; from pathlib import Path; [print(p, json.loads(p.read_text())["passed"]) for p in Path("eval/registration/upstream_parity/results").glob("*.json")]'
```

For exact integer state such as cost-volume argmins and optimizer step counters,
the scripts require bitwise equality. Floating-point ConvexAdam tensors use tight
CPU tolerances (`1e-6` internally and `1e-5` for the final resampled field).
Anatomix uses `1e-5` for its Adam parameter snapshots and final field; its other
floating-point intermediates use `1e-6` and integer state remains exact.
LoCoR uses `1e-4` for optimizer state and `2e-4` voxel for final fields because the
modular implementation backpropagates the two directional terms separately,
whereas upstream stacks them before backward; those mathematically equal
expressions have a slightly different floating-point accumulation order. A
tolerance is not a score threshold: any row outside it fails the process.

These are quick reproduction checks, not accuracy benchmarks. They prove that
the modular and upstream implementations execute the same controlled numerical
experiment; dataset-level registration accuracy is documented separately.
