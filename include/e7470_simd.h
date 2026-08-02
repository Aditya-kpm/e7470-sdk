#pragma once
#ifndef E7470_SIMD_H
#define E7470_SIMD_H

/*
 * e7470_simd.h — AVX2 Patterns, Tiling Constants, Prefetch, Store Policy
 * Dell Latitude E7470 / Intel Core i5-6300U (Skylake-U)
 *
 * Enforces: Rules 4, 5, 6, 7, 8, 9, 17
 *
 * Skylake-U AVX2 execution facts baked into this header:
 *   FMA instruction:  _mm256_fmadd_ps
 *   FMA latency:      4 cycles
 *   FMA issue ports:  2  (Port 0 and Port 1)
 *   FMA throughput:   2 ops/cycle/core
 *   YMM registers:    16 architectural (256-bit, 8 floats each)
 *   Required chains:  latency × ports = 4 × 2 = 8 independent accumulators
 *                     to saturate both ports every cycle without dependency stalls
 *   Register budget:  8 YMM committed to accumulators → 8 YMM remain for operand staging
 *                     8 × 8 floats = 64 floats max tile holdable in registers
 *
 * NOTE: MKL is NOT used. All compute patterns are hand-coded to Skylake-U
 * micro-architecture. Intel dropped Skylake optimization in MKL 2023+.
 * Our intrinsic paths outperform MKL's generic fallback on this chip.
 */

#include <immintrin.h>
#include "e7470_power.h"

/* ================================================================
 * SECTION 1 — Cache Tier & Tiling Constants (Rule 7)
 *
 * Size the innermost working-set tile to fit the desired cache tier.
 * Tiling order: L1 first, fall back to L2, then L3 as last resort.
 * ================================================================ */

/* L1 Data Cache: 32KB, 8-way, 64B line, PRIVATE per core.
 * Use HALF (16KB) as the safe hot working-set — leaves room for
 * the instruction stream, stack, and OS/TLB overhead.             */
#define E7470_L1_TILE_BYTES         16384u
#define E7470_L1_TILE_FLOATS        (E7470_L1_TILE_BYTES  / 4u)    /* 4096  */
#define E7470_L1_TILE_F64           (E7470_L1_TILE_BYTES  / 8u)    /* 2048  */

/* L2 Cache: 256KB, 4-way, 64B line, PRIVATE per core.            */
#define E7470_L2_TILE_BYTES         262144u
#define E7470_L2_TILE_FLOATS        (E7470_L2_TILE_BYTES  / 4u)    /* 65536 */
#define E7470_L2_TILE_F64           (E7470_L2_TILE_BYTES  / 8u)    /* 32768 */

/* L3 Cache: 3MB, 12-way, 64B line, SHARED across both cores.
 * Use as the fallback tier only — shared means contention under
 * dual-core load.                                                  */
#define E7470_L3_TILE_BYTES         3145728u
#define E7470_L3_TILE_FLOATS        (E7470_L3_TILE_BYTES  / 4u)    /* 786432 */
#define E7470_L3_TILE_F64           (E7470_L3_TILE_BYTES  / 8u)    /* 393216 */

/* YMM register budget breakdown (Rule 6):
 *   16 total YMM registers.
 *    8 committed to accumulator chains (below).
 *    8 remaining for staging input operands.
 * A tile larger than 8 YMM × 8 floats = 64 floats SPILLS to L1D. */
#define E7470_YMM_TOTAL             16u
#define E7470_YMM_ACCUMULATORS      8u
#define E7470_YMM_STAGING           8u          /* = YMM_TOTAL - YMM_ACCUMULATORS */
#define E7470_MAX_TILE_IN_REGS_F32  64u         /* 8 YMM × 8 floats               */

/* µop cache limit (Rule 8):
 * Skylake µop cache: ~1536 entries.
 * Keep innermost loop body under 1400 µops to avoid decoder thrash. */
#define E7470_UOPS_CACHE_SIZE       1536u
#define E7470_UOPS_LOOP_BODY_MAX    1400u

/* ================================================================
 * SECTION 2 — Prefetch Distance Helper (Rule 9)
 *
 * Formula:  N = ceil(300 / cycles_per_iter)
 *   300 ≈ DDR4-2133 round-trip at 2.6 GHz sustained clock.
 *   cycles_per_iter = ACTUAL measured cycles for your loop in its
 *   data-size context — NOT the theoretical compute-bound rate.
 *
 * ================================================================
 * CRITICAL: DO NOT software-prefetch in sequential DRAM-scale loops.
 * ================================================================
 * Skylake's hardware prefetcher detects linear stride access patterns
 * automatically and prefetches up to 4 streams per 4KB page. For
 * REDUCE8_STEP loops over arrays > L3 size:
 *   - The HW prefetcher handles it. You got 17 GB/s without SW prefetch.
 *   - Software prefetch at a large distance (e.g. 4800 floats) floods
 *     Skylake's 12 LFBs and 20 L2 MSHRs with speculative requests,
 *     BLOCKS the HW prefetcher's demand fetches, and causes 4x regression.
 *   - Software prefetch at a tiny distance (e.g. 96 floats) is harmless
 *     but pointless — the HW prefetcher already fetched those lines.
 *
 * WHERE software prefetch IS correct and useful:
 *
 *   1. TILING BOUNDARY (L2 or L3 tier):
 *      While computing the current tile (e.g. L1 tile of 4096 floats),
 *      prefetch the FIRST cache lines of the NEXT tile with HINT_T1 (L2)
 *      or HINT_T2 (L3) at the start of the current tile. This warms the
 *      next tile before you need it, without polluting the current working
 *      set or saturating MSHRs.
 *
 *      Example (at L2/L3 tiling boundary):
 *        // Before inner loop on tile T, warm tile T+1:
 *        E7470_PREFETCH_T1(next_tile_ptr, 0);  // HINT_T1 = bring to L2
 *
 *   2. IRREGULAR ACCESS (scatter-gather, pointer chasing):
 *      HW prefetcher can't predict non-linear strides. Compute the
 *      future index explicitly and issue a prefetch.
 *      N = ceil(300 / cycles_per_iter_measured).
 *
 * Default constant (kept for irregular/small-stride use only): */
#define E7470_PREFETCH_DIST_DEFAULT     12

/* Compute prefetch distance: ceil(300 / cycles_per_iter).
 * cycles_per_iter MUST be your ACTUAL measured loop speed,
 * NOT the theoretical FMA-bound throughput rate.
 * Example: if loop is DRAM-bound at 76 cycles/iter -> N = ceil(300/76) = 4.
 *          if loop is compute-bound at 4 cycles/iter -> N = ceil(300/4) = 75. */
#define E7470_PREFETCH_DIST(cycles_per_iter) \
    (((E7470_DRAM_LATENCY_CYCLES) + (int)(cycles_per_iter) - 1) \
     / (int)(cycles_per_iter))

/* T0: fetch into L1D (for compute-bound loops touching data soon)       */
#define E7470_PREFETCH_T0(ptr, ahead_floats) \
    _mm_prefetch((const char *)((ptr) + (ahead_floats)), _MM_HINT_T0)

/* T1: fetch into L2  (for tiling: warm next L2 tile while on current)   */
#define E7470_PREFETCH_T1(ptr, ahead_floats) \
    _mm_prefetch((const char *)((ptr) + (ahead_floats)), _MM_HINT_T1)

/* T2: fetch into L3  (for tiling: warm next L3 tile while on current)   */
#define E7470_PREFETCH_T2(ptr, ahead_floats) \
    _mm_prefetch((const char *)((ptr) + (ahead_floats)), _MM_HINT_T2)

/* Legacy alias — kept for compatibility; same as T0 */
#define E7470_PREFETCH_F32(ptr, ahead_floats) \
    _mm_prefetch((const char *)((ptr) + (ahead_floats)), _MM_HINT_T0)

/* ================================================================
 * SECTION 3 — Store Policy Selector (Rule 17)
 *
 * NT (non-temporal stream): Use ONLY when the output buffer will
 *    NOT be re-read soon. Bypasses cache — good for write-only output.
 *
 * WB (write-back cached): Use when the output IS the next step's
 *    input (e.g. iterative solvers, physics integrators).
 *    Non-temporal on these defeats the cache reuse next step needs.
 *
 * You MUST choose explicitly. Do not default to either.
 * ================================================================ */

/* Non-temporal store — write-only output, won't be re-read soon  */
#define E7470_STORE_NT(float_ptr, ymm_val)   _mm256_stream_ps((float_ptr), (ymm_val))

/* Write-back store — output will be re-read in the next iteration */
#define E7470_STORE_WB(float_ptr, ymm_val)   _mm256_store_ps((float_ptr),  (ymm_val))

/* ================================================================
 * SECTION 4 — FMA Convenience (Rule 4)
 *
 * ALWAYS use _mm256_fmadd_ps. Never separate _mm256_mul_ps +
 * _mm256_add_ps — that halves throughput and increases latency.
 * ================================================================ */

/* result = a*b + c  (fused: 1 instruction, 4-cycle latency, 0.5 CPI) */
#define E7470_FMA(a, b, c)   _mm256_fmadd_ps((a), (b), (c))

/* Negated FMA: result = -(a*b) + c */
#define E7470_FNMA(a, b, c)  _mm256_fnmadd_ps((a), (b), (c))

/* ================================================================
 * SECTION 5 — 8-Accumulator FMA Reduction (Rules 4, 5, 6)
 *
 * Pattern: declare 8 independent YMM accumulators, feed one pair of
 * 8-float vectors into each per iteration, fold at the end.
 *
 * WHY 8: Skylake FMA latency = 4 cycles, 2 issue ports.
 *        To keep both ports busy every cycle without stalling on a
 *        dependency chain: latency × ports = 4 × 2 = 8 chains.
 *        Fewer chains → ports stall waiting for the last FMA to
 *        complete before the next dependent FMA can issue.
 *
 * REGISTER COST: 8 accumulators = 8 YMM. Leaves 8 YMM for staging.
 *
 * ---- Usage (dot product of two float arrays, N multiple of 64) ----
 *
 *   // L1/L2-SCALE (working set fits in L2, 65536 floats or less):
 *   // Software prefetch helps here because HW prefetcher may lag.
 *   E7470_REDUCE8_DECLARE(dot);
 *   for (size_t i = 0; i < N; i += 64) {
 *       E7470_PREFETCH_T0(a + i, E7470_PREFETCH_DIST_DEFAULT * 8); // ~96 floats
 *       E7470_PREFETCH_T0(b + i, E7470_PREFETCH_DIST_DEFAULT * 8);
 *       E7470_REDUCE8_STEP(dot, a + i, b + i);
 *   }
 *   float result = E7470_REDUCE8_FOLD(dot);
 *
 *   // DRAM-SCALE (working set >> L3, e.g. 32MB arrays):
 *   // DO NOT software-prefetch. Skylake HW prefetcher detects the
 *   // linear stride and handles it. Adding SW prefetch at large distances
 *   // saturates MSHRs (12 LFBs, 20 L2 MSHRs), blocks the HW prefetcher,
 *   // and causes 4x+ throughput regression. Measured: 17 GB/s without
 *   // SW prefetch, 4 GB/s with 4800-float SW prefetch. Let HW win.
 *   E7470_REDUCE8_DECLARE(dot);
 *   for (size_t i = 0; i < N; i += 64) {
 *       // No prefetch here. Hardware prefetcher owns this.
 *       E7470_REDUCE8_STEP(dot, a + i, b + i);
 *   }
 *   float result = E7470_REDUCE8_FOLD(dot);
 *
 * ---- For plain sum (no multiply): use E7470_SUM8_STEP below.
 * ================================================================ */

/* Declare 8 independent YMM accumulators, initialised to zero.    */
#define E7470_REDUCE8_DECLARE(acc)              \
    __m256 acc##_0 = _mm256_setzero_ps();       \
    __m256 acc##_1 = _mm256_setzero_ps();       \
    __m256 acc##_2 = _mm256_setzero_ps();       \
    __m256 acc##_3 = _mm256_setzero_ps();       \
    __m256 acc##_4 = _mm256_setzero_ps();       \
    __m256 acc##_5 = _mm256_setzero_ps();       \
    __m256 acc##_6 = _mm256_setzero_ps();       \
    __m256 acc##_7 = _mm256_setzero_ps()

/*
 * One reduction step: load 8 × 8 = 64 contiguous floats from base_a[]
 * and base_b[], issue 8 independent FMAs into the 8 accumulator chains.
 *
 * Requirements:
 *   - base_a and base_b must be 32-byte (AVX) aligned.
 *   - Call advances logically by 64 floats. Caller increments pointer.
 */
#define E7470_REDUCE8_STEP(acc, base_a, base_b)                                         \
do {                                                                                      \
    const float *_a = (const float *)(base_a);                                           \
    const float *_b = (const float *)(base_b);                                           \
    acc##_0 = _mm256_fmadd_ps(_mm256_load_ps(_a +  0), _mm256_load_ps(_b +  0), acc##_0); \
    acc##_1 = _mm256_fmadd_ps(_mm256_load_ps(_a +  8), _mm256_load_ps(_b +  8), acc##_1); \
    acc##_2 = _mm256_fmadd_ps(_mm256_load_ps(_a + 16), _mm256_load_ps(_b + 16), acc##_2); \
    acc##_3 = _mm256_fmadd_ps(_mm256_load_ps(_a + 24), _mm256_load_ps(_b + 24), acc##_3); \
    acc##_4 = _mm256_fmadd_ps(_mm256_load_ps(_a + 32), _mm256_load_ps(_b + 32), acc##_4); \
    acc##_5 = _mm256_fmadd_ps(_mm256_load_ps(_a + 40), _mm256_load_ps(_b + 40), acc##_5); \
    acc##_6 = _mm256_fmadd_ps(_mm256_load_ps(_a + 48), _mm256_load_ps(_b + 48), acc##_6); \
    acc##_7 = _mm256_fmadd_ps(_mm256_load_ps(_a + 56), _mm256_load_ps(_b + 56), acc##_7); \
} while (0)

/*
 * Variant: plain accumulate (no multiply). Useful for summing a
 * single array. Loads 64 floats and adds into 8 accumulator chains.
 */
#define E7470_SUM8_STEP(acc, base_a)                                                     \
do {                                                                                      \
    const float *_a = (const float *)(base_a);                                           \
    acc##_0 = _mm256_add_ps(_mm256_load_ps(_a +  0), acc##_0);                          \
    acc##_1 = _mm256_add_ps(_mm256_load_ps(_a +  8), acc##_1);                          \
    acc##_2 = _mm256_add_ps(_mm256_load_ps(_a + 16), acc##_2);                          \
    acc##_3 = _mm256_add_ps(_mm256_load_ps(_a + 24), acc##_3);                          \
    acc##_4 = _mm256_add_ps(_mm256_load_ps(_a + 32), acc##_4);                          \
    acc##_5 = _mm256_add_ps(_mm256_load_ps(_a + 40), acc##_5);                          \
    acc##_6 = _mm256_add_ps(_mm256_load_ps(_a + 48), acc##_6);                          \
    acc##_7 = _mm256_add_ps(_mm256_load_ps(_a + 56), acc##_7);                          \
} while (0)

/*
 * Fold 8 YMM accumulators to a single float scalar.
 * Pairwise add-reduce → 4 → 2 → 1 YMM → horizontal reduction.
 * Inline to ensure the compiler sees all 8 YMM registers and can
 * keep them in the architectural register file without spilling.
 */
static inline float e7470__reduce8_fold_impl(
    __m256 a0, __m256 a1, __m256 a2, __m256 a3,
    __m256 a4, __m256 a5, __m256 a6, __m256 a7)
{
    /* Level 1: 8 → 4 */
    __m256 s01   = _mm256_add_ps(a0, a1);
    __m256 s23   = _mm256_add_ps(a2, a3);
    __m256 s45   = _mm256_add_ps(a4, a5);
    __m256 s67   = _mm256_add_ps(a6, a7);
    /* Level 2: 4 → 2 */
    __m256 s0123 = _mm256_add_ps(s01, s23);
    __m256 s4567 = _mm256_add_ps(s45, s67);
    /* Level 3: 2 → 1 YMM (8 floats) */
    __m256 total = _mm256_add_ps(s0123, s4567);
    /* Horizontal reduction: 256-bit → scalar */
    __m128 lo  = _mm256_castps256_ps128(total);
    __m128 hi  = _mm256_extractf128_ps(total, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

/* Convenience macro: fold a named accumulator group to a scalar.  */
#define E7470_REDUCE8_FOLD(acc) \
    e7470__reduce8_fold_impl(   \
        acc##_0, acc##_1, acc##_2, acc##_3, \
        acc##_4, acc##_5, acc##_6, acc##_7)

/* ================================================================
 * SECTION 6 — Aligned Load / Store Helpers
 * ================================================================ */

/* Load 8 floats from a 32-byte-aligned address */
#define E7470_LOAD8(ptr)         _mm256_load_ps(ptr)

/* Load 8 floats from an unaligned address (use sparingly) */
#define E7470_LOADU8(ptr)        _mm256_loadu_ps(ptr)

/* Broadcast a single float scalar to all 8 lanes */
#define E7470_BCAST(scalar_ptr)  _mm256_broadcast_ss(scalar_ptr)

/* Set all 8 lanes to an immediate float value */
#define E7470_SET1(val)          _mm256_set1_ps(val)

/* Zero a YMM register */
#define E7470_ZERO()             _mm256_setzero_ps()

#endif /* E7470_SIMD_H */
