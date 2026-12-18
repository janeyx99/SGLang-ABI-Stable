# CUDA stable ABI

`TORCH_TARGET_VERSION=0x020B000000000000ULL` selects the PyTorch 2.11 stable
C++ ABI for the CUDA AOT kernels. The release build uses PyTorch 2.15.0 and
CUDA 13.4. The `sglang-kernel` wheel requires `torch>=2.11`; this does not
relax SGLang's own PyTorch pin or guarantee compatibility across CUDA major
versions, GPU architectures or operating systems. The `abi3` wheel tag covers
CPython, not PyTorch.

Both common operator libraries (`sm90/common_ops.abi3.so` with fast math and
`sm100/common_ops.abi3.so` with precise math) and `infllm_ops.abi3.so` register
through the dispatcher. They load via `torch.ops.load_library` without linking
`torch_python`. ROCm, MUSA and SAIL keep their existing extension entry points
and ATen ABI. Keep backend-specific operations separate from Tensor API
differences when editing shared kernels.

The InfLLM Python API is unchanged; its internal inference operator omits the
unused generator. GGUF checks dense byte intervals for overlap because the
2.11 stable ABI has no overlap query. This also catches overlapping addresses
wrapped by distinct storages. Non-dense inputs are not rejected by this check.

## Build and audit

From the repository root on a native Linux builder with Docker Buildx, Git,
binutils and Python 3.11 or newer:

```bash
python -m pip install packaging torch-abi-audit==0.2.0 pytest
python scripts/build_abi_cuda_wheels.py --plan
python scripts/build_abi_cuda_wheels.py --output-dir /tmp/abi-wheels
```

Use an empty output directory. The script reads package versions from
`python/pyproject.toml`, builds the kernel by default and records sources,
wheel hashes and symbol audits in `build-manifest.json`. To build `sgl-fa3` too,
supply a trusted checkout via `--fa3-source /path/to/sgl-flash-attn` (x86_64
only). The script copies local changes and runs the checkout's build code.
It does not publish wheels. SGLang uses the official `sgl-flash-mla` wheel;
no local FlashMLA build is required.

For a local single-architecture development build, pass e.g.
`-Ccmake.define.SGL_KERNEL_CUDA_ARCHITECTURES=90a` for H100 or `100f` for GB300
to `pip wheel` in this directory. Do not use this override for releases.
Audit a wheel without a CUDA local version with
`python scripts/audit_cuda_wheels.py --pypi /path/to/wheel.whl`.

## Reuse the same wheel

Install the same kernel wheel in separate GPU environments with the minimum
and release PyTorch runtimes. Run from the repository root:

```bash
python -m pip install --no-deps /tmp/abi-wheels/sglang_kernel-*.whl
python -m pytest --noconftest -q python/sglang/kernels/aot/tests/test_{stable_abi,infllm_stable_abi}.py
```

For bitwise InfLLM comparisons, point `SGL_KERNEL_INFLLM_REFERENCE_LIBRARY` at
an original extension built for the baseline runtime and set
`SGL_KERNEL_INFLLM_WRITE_REFERENCE` to a new directory. On each other runtime,
set `SGL_KERNEL_INFLLM_REFERENCE_DATA` to that directory instead. Without a
reference, the binary comparisons skip. The manual **Validate CUDA ABI wheels**
workflow tests a single build on both runtime endpoints without publishing it.
