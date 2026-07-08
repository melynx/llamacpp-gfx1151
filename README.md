# llamacpp-gfx1151

Prefill-tuning patches and a reproducible multiarch build recipe for
[llama.cpp](https://github.com/ggml-org/llama.cpp) on **AMD Strix Halo**
(Ryzen AI Max+ 395 — Radeon 8060S iGPU, `gfx1151` / RDNA 3.5).

## Why

Upstream llama.cpp's default MMQ tiling is mistuned for `gfx1151`, leaving a large
amount of **prefill** throughput on the table (see llama.cpp issue
[#21284](https://github.com/ggml-org/llama.cpp/issues/21284)). This patchset retunes it.

Measured on `neko-strix-395` — Qwen3.5-122B-A10B `UD-Q5_K_XL`, iGPU, flash-attn on,
`--no-mmap`, pp512 (mean of 4 runs):

| build | pp512 (prefill) | tg128 (gen) |
|---|---:|---:|
| stock (`a410713`) | 278 t/s | 23.6 t/s |
| **+ this patch** | **437 t/s (+57%)** | 23.6 t/s |

Generation is unchanged (the win is prefill). Verified a **no-op / no regression** on the
`gfx1201` (RDNA 4) Radeon AI PRO R9700 eGPU.

> Context: +57% prefill *at IOMMU-on* also beats the box's best-ever IOMMU-off number
> (~322), so this makes the Thunderbolt-eGPU-vs-IOMMU prefill tradeoff irrelevant — keep
> IOMMU on, keep the eGPU, and prefill is faster than any prior config.

## The patch

`patches/0001-gfx1151-21284-prefill-tuning.patch` — **5 files, gfx1151-only** (every change is
gated on `RDNA3` / `RDNA3_5`, so it is inert for RDNA4/gfx1201 and every other arch):

| file | change |
|---|---|
| `ggml/src/ggml-cuda/mmq.cuh` | `mmq_x_max=48`, `mmq_y=64`, `nwarps=4` for RDNA3_5 (the VGPR-spill fix — dominant win) |
| `ggml/src/ggml-cuda/common.cuh` | `ggml_cuda_dp4a` → `__builtin_amdgcn_sudot4` |
| `ggml/src/ggml-cuda/gated_delta_net.cu` | `expf` → `__expf` (linear-attention gate) |
| `ggml/src/ggml-cuda/unary.cuh` | SiLU `expf` → `__expf` |
| `ggml/src/ggml-cuda/quantize.cu` | `roundf` → `__float2int_rn` |

Applies cleanly via `git apply` / `git am` to both the pinned rev **`a410713`** and current
master **`c264f65`** (Jul 2026). `patches/gfx1151-21284.diff` is the same change as a plain diff.

### Deviations from the original #21284 gist

Two files from the [gist](https://gist.github.com/pedapudi/183f337e687630a43eacb293e157c9bd)
are **deliberately omitted**:

- **`mmvq.cu`** — vetted and confirmed a **no-op** for gfx1151: the gist reroutes it to an
  `MMVQ_PARAMETERS_RDNA3_5` enum that has no param branch, so it resolves to the same
  `nwarps=1, rows=1` defaults as RDNA2. A real *generation* tune would need a measured `nwarps`
  whitelist (arch-specific — RDNA4 accelerates Q4_K/Q5_K, RDNA3.0 regresses on them). See
  [`notes/mmvq.md`](notes/mmvq.md).
- **`concat.cu`** — a loop-invariant hoist in a non-hot kernel (negligible), and its hunk did
  not apply to `a410713`.

Neither contributes to the +57% prefill result.

## Build

Multiarch (`gfx1151` + `gfx1201`) ROCm build matching lemonade's recipe, run in an
`ubuntu:24.04` container against the TheRock multiarch ROCm nightly SDK. Key flags:
`GPU_TARGETS="gfx1151;gfx1200;gfx1201"`, `GGML_HIP_ROCWMMA_FATTN=OFF`.

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git apply /path/to/patches/0001-gfx1151-21284-prefill-tuning.patch
# then build per build/build-multiarch.sh (GPU_TARGETS, GGML_HIP_ROCWMMA_FATTN=OFF, ...)
```

See `build/build-multiarch.sh` for the full recipe. Deploy: swap the bundle into lemonade's
`.../bin/llamacpp/rocm-nightly/`, re-grafting the dedicated `gfx120X` rocBLAS Tensile files
(the TheRock *multiarch* SDK ships broken gfx1200/1201 Tensile).

## Maintenance

- `build/apply21284.py` — exact-match string-replace re-port (asserts each edit matches
  exactly once). Use this to regenerate the patch if master drifts and a hunk stops applying.
- gfx1151 gets **both** `RDNA3` (via `__GFX11__`) and `RDNA3_5`, so all hunks activate.

Origin: llama.cpp#21284 (gist `pedapudi/183f337e687630a43eacb293e157c9bd`).
