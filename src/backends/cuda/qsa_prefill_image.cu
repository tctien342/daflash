// R19 private prefill image: the full QSA image plus the page-tiled prefill entry.
//
// Source-only asset. `qsa_full.cu` stays exactly what it is; this file is the
// single translation unit an image is built from when a host wants to arm the
// tiled prompt attention, and it is the only build recipe change:
//
//   nvcc --cubin --gpu-architecture=sm_120 --fmad=false --ftz=false
//     --prec-div=true --prec-sqrt=true src/backends/cuda/qsa_prefill_image.cu
//     -o "$SCRATCH/qsa_full.cubin"
//
// An image built from `qsa_full.cu` alone still serves every existing path; a host
// that armed the tiled path against such an image fails closed when it resolves
// `daflash_qsa_prefill_tiled_v1` instead of failing a chunk after its first
// positions are already on the card.
#include "qsa_full.cu"
// Keep last: the tiled cut's named namespace is what keeps the selected cut's
// file-scope names from reaching its body, and its entry is the one symbol this
// file adds.
#include "qsa_prefill_tiled.cu"
