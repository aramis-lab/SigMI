This directory vendors the upstream LoCoR Python package from `tmp/locor/src/locor`.

The files under `third_party/locor/locor` are intended to stay unmodified. Project
integration code lives under `eval/registration/metrics` and
`eval/registration/solvers` so changes are easy to identify and remove if LoCoR
becomes a normal dependency later.
