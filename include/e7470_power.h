#pragma once
#ifndef E7470_POWER_H
#define E7470_POWER_H

/* ================================================================
 * e7470_power.h — Thermal & Power Budget Constants
 * Dell Latitude E7470 / Intel Core i5-6300U (Skylake-U)
 *
 * Enforces: Rules 2, 21, 22, 23
 *
 * RULE 21: Design all workloads running > E7470_BURST_MAX_DURATION_S
 *          around the SUSTAINED state (15W / ~2.6 GHz), NOT burst.
 *
 * RULE 22: Burst state (20.5W / 2.9 GHz) may only be used for
 *          short-burst workloads with sufficient idle gap before them.
 *
 * RULE 23: When CPU + iGPU are both active, they share ONE 15W
 *          package envelope — do NOT budget them independently.
 *
 * RULE 2:  Use E7470_SUSTAINED_BW_GBS (24 GB/s) for memory-bound
 *          estimates, NOT the 34.1 GB/s theoretical peak.
 * ================================================================ */

/* ---- Sustained State (continuous load > 33 s) ------------ */
/* Design target for ALL long-running workloads.               */
#define E7470_SUSTAINED_CLOCK_MHZ       2600
#define E7470_SUSTAINED_TDP_W           15.0f

/* Rule 23: shared package ceiling when CPU + iGPU both active */
#define E7470_PACKAGE_TDP_SHARED_W      15.0f

/* ---- Burst State (< 33 s only, after idle Tau recovery) -- */
#define E7470_BURST_CLOCK_MHZ           2900
#define E7470_BURST_TDP_W               20.5f
#define E7470_BURST_MAX_DURATION_S      33

/* ---- Memory Bandwidth (Rule 2) ----------------------------------------
 *
 * Theoretical DDR4-2133 dual-channel peak: 34.1 GB/s
 *
 * WHY YOU WILL NEVER MEASURE 34.1 GB/s FROM THE CPU ALONE:
 *
 *   The 34.1 GB/s is an electrical signalling rate, not a usable data rate.
 *   Real overhead eating into it (always present, not fixable in software):
 *     - DRAM refresh cycles:          ~3.9% lost unconditionally
 *     - Row activation + precharge:   ~14ns per new DRAM row opened
 *     - DDR4 protocol overhead:       ~10-15% bus utilisation loss
 *     - Outstanding request limit:    Skylake has 12 L1D LFBs + 20 L2 MSHRs.
 *       To saturate 34.1 GB/s at 115ns DRAM latency you need 61 simultaneous
 *       outstanding requests. Hardware ceiling is 20. This alone caps
 *       single-core bandwidth at roughly: 20 x 64B / 115ns = ~11 GB/s min,
 *       which the HW prefetcher's burst chaining raises to ~17-20 GB/s.
 *
 * MEASURED single-core streaming ceiling on this chip:
 *   NT write-only (STORE_NT):          ~18-19 GB/s
 *   Mixed read+write (SAXPY):          ~17-18 GB/s
 *   Pure read streaming (dot product): ~16-17 GB/s
 *   4-thread streaming (DRAM-bound):   ~14 GB/s  <- WORSE, not better
 *
 * HOW TO USE MORE OF THE 34.1 GB/s:
 *   The 34.1 GB/s is a TOTAL SYSTEM BUDGET shared between CPU and iGPU.
 *   The Intel HD 520 accesses memory through the GT memory fabric — a
 *   separate path from the CPU L2/L3 hierarchy.
 *   Running CPU (compute-bound, cache-tiled) + iGPU (streaming, own path)
 *   simultaneously allows BOTH to consume their bandwidth independently,
 *   collectively pushing total system bandwidth toward the 34.1 GB/s ceiling.
 *   This is what E7470HeteroScheduler (e7470_sycl.hpp) is designed for.
 *
 * USE THESE CONSTANTS:                                                       */
#define E7470_THEORETICAL_BW_GBS            34.1f  /* electrical max, unreachable alone  */
#define E7470_CPU_SOLO_BW_CEILING_GBS       20.0f  /* single-core hw ceiling (LFB limit) */
#define E7470_SUSTAINED_BW_GBS              24.0f  /* read-streaming design target        */
#define E7470_SUSTAINED_BW_WRITE_GBS        18.0f  /* NT write-only measured ceiling      */

/* ---- Prefetch / DRAM Latency (feeds e7470_simd.h Rule 9) - */
/* DDR4-2133 round-trip at 2.6 GHz sustained clock            */
/* N_prefetch = ceil(300 / cycles_per_iter)                   */
#define E7470_DRAM_LATENCY_CYCLES       300
#define E7470_PREFETCH_DEFAULT_DIST     12      /* default: 12 iterations ahead */

/* ---- CPU / iGPU Shared Specs ----------------------------- */
#define E7470_CACHE_LINE_BYTES          64u     /* same for CPU and iGPU (Rule 18) */

#endif /* E7470_POWER_H */
