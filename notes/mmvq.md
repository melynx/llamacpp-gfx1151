# Note: why `mmvq.cu` is excluded from the patchset

**TL;DR — the original #21284 gist's `mmvq.cu` change is a no-op for gfx1151.** It adds an
`MMVQ_PARAMETERS_RDNA3_5` enum and reroutes gfx1151 to it, but adds **no matching branch** in
the functions that turn that enum into actual parameters, so gfx1151 resolves to exactly the
same values it did before. Committing it verbatim would change zero generated code.

## The trace (`ggml/src/ggml-cuda/mmvq.cu`)

gfx1151 (RDNA 3.5) currently maps to `MMVQ_PARAMETERS_RDNA2` in both `get_device_table_id()`
overloads. The gist changes that mapping to the new `MMVQ_PARAMETERS_RDNA3_5`. That enum is
consumed only by two `constexpr` functions:

- **`calc_nwarps(type, ncols_dst, table_id)`** — explicit branches for
  `GENERIC / GCN / RDNA4 / RDNA3_0 / TURING`, then `return 1;`. There is **no `RDNA2` branch and
  no `RDNA3_5` branch** → both fall through to `nwarps = 1`.
- **`calc_rows_per_block(...)`** — only `GENERIC / GCN / TURING` get a switch; everything else
  (incl. RDNA2, RDNA4, RDNA3_0, RDNA3_5) `return 1;` → `rows_per_block = 1`.

So `RDNA2` and the new `RDNA3_5` compute **identical** `nwarps=1, rows=1`. The reroute is inert.
(The enum insertion also shifts `MMVQ_PARAMETERS_RDNA4`'s numeric value, but all uses are
symbolic comparisons, so that's harmless too.)

## What a *real* mmvq tune would require

The only lever is adding a `calc_nwarps` branch for `RDNA3_5` that whitelists quant types to use
`nwarps = 8` instead of 1 — the way RDNA4 does. **Whether that helps is arch-specific and must be
measured:**

- RDNA4 gives `Q4_K / Q5_K / Q6_K` (and the simple types) `nwarps=8`.
- RDNA3_0 **deliberately excludes** `Q4_K / Q5_K / Q6_K` — the in-tree comment says they *regress*
  there in full quant sweeps.

gfx1151 (RDNA 3.5) sits between RDNA3.0 and RDNA4, so it could match either. Our workloads are
Q5_K (122B, iGPU) and Q4_K (27B) — exactly the types RDNA4 accelerates but RDNA3.0 rejects. This
is a *generation* (mat-vec / MoE `MUL_MAT_ID`) kernel, and our `tg` is memory-bound (~23.6 t/s),
so any win is likely single-digit % at most.

## Sweep results (measured, 2026-07-09)

Built `libggml-hip.so` variants giving the `RDNA3_5` mmvq path `nwarps ∈ {2,4,8}` for the K-quant
whitelist and measured `tg128` on the iGPU (gfx1151), vs the `nwarps=1` baseline:

| nwarps | 122B Q5_K | 35B-A3B Q4_K |
|---:|---:|---:|
| 1 (baseline) | 23.36 | **49.87 (best)** |
| 2 | **23.93 (+2.4%)** | 49.47 (−0.8%) |
| 4 | 21.70 (−7%) | 42.91 (−14%) |
| 8 | 19.43 (−17%) | 33.45 (−33%) |

**Conclusions:**
- The optimum is **per-quant, not universal**: `nwarps=2` gives a real +2.4% on **Q5_K** but is
  flat/slightly-negative on **Q4_K**.
- **`nwarps` 4 and 8 regress hard on both** — the RDNA4-style broad `nwarps=8` whitelist (what the
  gist's routing was heading toward) would have *hurt* every gfx1151 workload. **gfx1151 ≠ RDNA4
  for mmvq** — it behaves closer to RDNA3.0's caution about K-quants.

**Status:** the only defensible tune is `nwarps=2` gated to **Q5_K only** (+2.4% on the 122B, safe
elsewhere). Marginal and single-type, so left out of the prefill-focused patchset unless explicitly
wanted as a separate `0002`. `concat.cu` is likewise excluded (loop micro-opt in a non-hot kernel;
hunk also didn't apply to a410713).
