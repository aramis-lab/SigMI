# SRWCR source

`local_least_squares_error.py` and `LICENSE` are copied unchanged from the
SRWCR baseline released with the [LoCoR experiments](https://github.com/honkamj/locor-experiments/tree/c17e4f3fa4246313d97cdafb6663602abdc59dbd).

- Archive: `devenv/srwcr-baseline.zip` at that revision.
- Archive source commit: `ba83cb3eb7c6b12c89aa277fdd8166cb09c09dc1`.
- Original code path: `srwcr-baseline-main/src/srwcr_baseline/local_least_squares_error.py`.
- Original license path: `srwcr-baseline-main/LICENSE`.
- Code SHA-256: `6a4f0d4c9d26e932b7ceb65365915ed1aa8c7caac6fbb5706ae000084e89c7bd`.

This is the LoCoR authors' independent baseline, not the original SRWCR
authors' implementation. Its custom backward differentiates only the source.
The continuous metric now uses `../srwcr_symmetric.py`: the same loss equations
with a single histogram forward and a shared spatial adjoint for both gradients.
Tests compare its outputs and moving gradients against this unchanged reference,
and check both histogram gradients against finite differences.
Intensity ranges are estimated before masking, and constant images are
undefined. With stride `s`, the cubic B-spline spatial kernel has width `4*s`.

The project-owned discrete adapter in `../srwcr.py` reuses its soft-bin and
spatial-filter functions, reducing histogram moments to obtain one conditional
cost per ConvexAdam control cell. See `../README.md` for the geometry,
normalization, caching, and independent parity checks. Upstream files remain
byte-for-byte unchanged; importing the metric does not require `third_party/`.
