# Unmodified upstream LoCoR source

The Python files in this directory are copied byte-for-byte from
[`honkamj/locor`](https://github.com/honkamj/locor) at commit
`d1b67058ba5e54d09283bb31b9d12d058881188f`. They are unmodified upstream
source files and remain covered by the included MIT license.

Only the dependency closure used by DeepMI's registration metric and solver is
included. DeepMI integration and behavioral changes belong outside this
directory, under `eval/registration/metrics`, `eval/registration/solvers`, and
`eval/registration/locor_adapter.py`.
