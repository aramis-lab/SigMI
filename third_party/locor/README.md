This directory vendors the upstream LoCoR Python package from `tmp/locor/src/locor`.

The files under `third_party/locor/locor` are intended to stay unmodified. Project
integration code lives in `eval/registration/locor_adapter.py` so changes are easy
to identify and remove if LoCoR becomes a normal dependency later.
