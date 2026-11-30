# requirements

| File | Scope |
|---|---|
| `requirements/cpu.txt` | CPU reproduction stack, Linux x86-64, CPython 3.13: PyPI pins; the three vendored Linux wheels are installed afterwards (commands in the file header) |
| `requirements/cpu-windows.txt` | CPU reproduction stack, Windows x86-64, CPython 3.13: PyPI pins incl. the original PyPI `ldpc==2.4.1`; the two vendored Windows wheels are installed afterwards (commands in the file header) |
| `route2production_gpu/requirements/gpu.txt` | GPU environment for the route-2 reproduction chain (torch, scipy, clifft, ninja and numpy pins of the production run; CUDA/nvcc version in its header) |
| `route2production_gpu/requirements/gpu-triton.txt` | triton pin for the route-2 chain, installed with `--no-deps` as the last step, after torch and `gpu.txt` |

Only CPython 3.13 is supported. The vendored wheels are installed with `--no-deps` after the
PyPI pins; the exact commands are at the top of each file and in `vendor/README.md`.
`pymupdf` is needed only by the overhead-comparison scripts that read third-party PDFs
(`overhead_comparison/`).

Windows note (repeated in `cpu-windows.txt`): the PyPI `stim` wheel imports `MSVCP140.dll`;
install the Microsoft Visual C++ 2015–2022 Redistributable (x64) if the import fails.
