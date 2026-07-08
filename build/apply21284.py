#!/usr/bin/env python3
# Deterministic application of llama.cpp #21284 gfx1151 prefill tuning to a410713.
# Each edit asserts the old text occurs EXACTLY once, else aborts (no silent misapply).
import sys, os

ROOT = "ggml/src/ggml-cuda"

EDITS = {
  "common.cuh": [
    ("#elif defined(RDNA3) || defined(RDNA4)\n    c = __builtin_amdgcn_sudot4( true, a, true, b, c, false);",
     "#elif defined(RDNA3) || defined(RDNA3_5) || defined(RDNA4)\n    c = __builtin_amdgcn_sudot4( true, a, true, b, c, false);"),
  ],
  "gated_delta_net.cu": [
    ("            const float g_val = expf(*g_t);",
     "#if defined(GGML_USE_HIP) && defined(RDNA3)\n            const float g_val = __expf(*g_t);\n#else\n            const float g_val = expf(*g_t);\n#endif"),
    ("                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];",
     "#if defined(GGML_USE_HIP) && defined(RDNA3)\n                kv_shard += __expf(g_t[i]) * s_shard[r] * k_reg[r];\n#else\n                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];\n#endif"),
    ("                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;",
     "#if defined(GGML_USE_HIP) && defined(RDNA3)\n                const float g_val_i = __expf(g_t[i]);\n#else\n                const float g_val_i = expf(g_t[i]);\n#endif\n                s_shard[r]  = g_val_i * s_shard[r] + k_reg[r] * delta_col;"),
  ],
  "mmq.cuh": [
    # A: host x_max (a410713-tailored: no amd_mfma in the return)
    ("static int get_mmq_x_max_host(const int cc) {\n    return (turing_mma_available(cc) || amd_wmma_available(cc)) ? 128 :",
     "static int get_mmq_x_max_host(const int cc) {\n    // RDNA3_5 (GFX1151): mmq_x_max=48 for optimal VGPR/performance balance\n    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {\n        return 48;\n    }\n    return (turing_mma_available(cc) || amd_wmma_available(cc)) ? 128 :"),
    # B: device x_max (a410713-tailored)
    ("static constexpr __device__ int get_mmq_x_max_device() {\n#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)\n    return 128;\n#else // defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)",
     "static constexpr __device__ int get_mmq_x_max_device() {\n#if defined(TURING_MMA_AVAILABLE)\n    return 128;\n#elif defined(AMD_WMMA_AVAILABLE)\n#if defined(RDNA3_5)\n    return 48;\n#else\n    return 128;\n#endif\n#else // defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)"),
    # C: host y
    ("static int get_mmq_y_host(const int cc) {\n    return GGML_CUDA_CC_IS_AMD(cc) ? (GGML_CUDA_CC_IS_RDNA1(cc) ? 64 : 128) :",
     "static int get_mmq_y_host(const int cc) {\n    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {\n        return 64;\n    }\n    return GGML_CUDA_CC_IS_AMD(cc) ? (GGML_CUDA_CC_IS_RDNA1(cc) ? 64 : 128) :"),
    # D: device y
    ("static constexpr __device__ int get_mmq_y_device() {\n#if defined(GGML_USE_HIP)\n#if defined(RDNA1)\n    return 64;",
     "static constexpr __device__ int get_mmq_y_device() {\n#if defined(GGML_USE_HIP)\n#if defined(RDNA3_5)\n    return 64;\n#elif defined(RDNA1)\n    return 64;"),
    # E: nwarps host
    ("static int mmq_get_nwarps_host(const int cc, const int warp_size) {\n    return amd_mfma_available(cc) ? 8 : 256/warp_size;",
     "static int mmq_get_nwarps_host(const int cc, const int warp_size) {\n    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {\n        return 4;\n    }\n    return amd_mfma_available(cc) ? 8 : 256/warp_size;"),
    # F: nwarps device
    ("static constexpr __device__ int mmq_get_nwarps_device() {\n#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)\n    return 8;",
     "static constexpr __device__ int mmq_get_nwarps_device() {\n#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)\n#if defined(RDNA3_5)\n    return 4;\n#else\n    return 8;\n#endif"),
  ],
  "mmvq.cu": [
    ("    MMVQ_PARAMETERS_RDNA3_0,\n    MMVQ_PARAMETERS_RDNA4",
     "    MMVQ_PARAMETERS_RDNA3_0,\n    MMVQ_PARAMETERS_RDNA3_5,\n    MMVQ_PARAMETERS_RDNA4"),
    ("#elif defined(RDNA2) || defined(RDNA3_5)\n    return MMVQ_PARAMETERS_RDNA2;",
     "#elif defined(RDNA3_5)\n    return MMVQ_PARAMETERS_RDNA3_5;\n#elif defined(RDNA2)\n    return MMVQ_PARAMETERS_RDNA2;"),
    ("    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {\n        return MMVQ_PARAMETERS_RDNA2;\n    }",
     "    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {\n        return MMVQ_PARAMETERS_RDNA3_5;\n    }\n    if (GGML_CUDA_CC_IS_RDNA2(cc)) {\n        return MMVQ_PARAMETERS_RDNA2;\n    }"),
  ],
  "quantize.cu": [
    ("    q.x = roundf(xi.x*d_inv);\n    q.y = roundf(xi.y*d_inv);\n    q.z = roundf(xi.z*d_inv);\n    q.w = roundf(xi.w*d_inv);",
     "#if defined(GGML_USE_HIP) && defined(RDNA3)\n    // Use __float2int_rn for faster rounding on RDNA3.5\n    q.x = (char)__float2int_rn(xi.x * d_inv);\n    q.y = (char)__float2int_rn(xi.y * d_inv);\n    q.z = (char)__float2int_rn(xi.z * d_inv);\n    q.w = (char)__float2int_rn(xi.w * d_inv);\n#else\n    q.x = roundf(xi.x*d_inv);\n    q.y = roundf(xi.y*d_inv);\n    q.z = roundf(xi.z*d_inv);\n    q.w = roundf(xi.w*d_inv);\n#endif"),
  ],
  "unary.cuh": [
    ("__device__ __forceinline__ float ggml_cuda_op_silu_single(float x) {\n    return x / (1.0f + expf(-x));\n}",
     "__device__ __forceinline__ float ggml_cuda_op_silu_single(float x) {\n#if defined(GGML_USE_HIP) && defined(RDNA3)\n    return x / (1.0f + __expf(-x));\n#else\n    return x / (1.0f + expf(-x));\n#endif\n}"),
  ],
}

fail = False
plan = {}
for fname, edits in EDITS.items():
    path = os.path.join(ROOT, fname)
    with open(path) as f:
        content = f.read()
    new = content
    for i, (old, repl) in enumerate(edits):
        n = new.count(old)
        if n != 1:
            print(f"FAIL {fname} edit#{i}: found {n} occurrences (need 1)")
            fail = True
        else:
            new = new.replace(old, repl, 1)
            print(f"ok   {fname} edit#{i}")
    plan[path] = new

if fail:
    print("\n== ABORTED: one or more edits did not match exactly once. No files written. ==")
    sys.exit(1)

for path, new in plan.items():
    with open(path, "w") as f:
        f.write(new)
print("\n== ALL EDITS APPLIED CLEANLY ==")
