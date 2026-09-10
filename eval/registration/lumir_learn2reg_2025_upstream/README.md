# Upstream LUMIR Learn2Reg 2025 evaluation source

The Python files, surface-distance package, and evaluation JSON files in this
directory are copied from
[`JHU-MedImage-Reg/LUMIR25_L2R25`](https://github.com/JHU-MedImage-Reg/LUMIR25_L2R25)
at commit `62d3ae43230c25bfb2ddf403ffacbfd340bc7483`.

They remain covered by the included MIT license. Project integration belongs
outside this directory, primarily in
`eval/registration/evaluations/lumir_learn2reg_2025.py` and
`eval/registration/exports.py`.

The upstream `evaluation.py` and `utils.py` are retained for provenance. The
registration adapter directly reuses the vendored digital-diffeomorphism and
surface-distance implementations without importing the upstream container
entrypoint and its `evalutils` dependency.

Local compatibility change: the four removed NumPy aliases `np.Inf` in
`surface_distance/metrics.py` are spelled `np.inf` for NumPy 2. This preserves
the upstream infinity values and empty-surface behavior; all other source is unchanged.
