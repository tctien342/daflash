# CUDA packed row compile-only candidate (KER-01)

`q8_0_matvec.cu` implements one contiguous GGUF Q8_0 dot product in packed
block/lane order. It reads the little-endian binary16 scale and signed
quants in place; no unpacked weight buffer is allocated. It is an isolated
CUDA C++ source asset, not a kernel registry entry, optimized matvec, or
runtime feature. Cargo does not run a GPU compiler or link this file.

The versioned entry `daflash_q8_0_dot_v1` expects one block with one thread.
A future caller must supply a positive count of full Q8_0 blocks fitting
`unsigned int`, a checked weight span of 34 bytes/block, an aligned f32
activation span of 32 values/block, and an aligned f32 output. These spans
must not overlap and must remain live through completion. The single
thread writes one output after the final block; there is no launch,
allocation, validation, or completion owner in this slice.

From the repository root, with `SCRATCH` set to an existing writable
scratch directory, emit device LLVM IR (no installation or device needed):

```sh
clang++ -cc1 -triple nvptx64-nvidia-cuda -target-cpu sm_70 -fcuda-is-device \
  -std=c++17 -ffp-contract=off -Werror -emit-llvm -x cuda \
  src/backends/cuda/q8_0_matvec.cu -o "$SCRATCH/q8_0_matvec.ll"
grep -E 'target triple = "nvptx64-nvidia-cuda"|ptx_kernel.*@daflash_q8_0_dot_v1' \
  "$SCRATCH/q8_0_matvec.ll"
```

Apple Clang 21 on Darwin arm64 produced NVPTX-target LLVM IR with the
`ptx_kernel` entry. Replacing `-emit-llvm` with `-S` and selecting a
`.ptx` output failed because the installed compiler has no NVPTX code
generator; `nvcc` was unavailable. The IR is not loadable PTX or a
device binary. Native compilation, launch and numerical comparison against
the CPU row fixture remain open. Nothing in the inventory claims that this
asset can be submitted.
