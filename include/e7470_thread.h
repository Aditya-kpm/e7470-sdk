#pragma once
#ifndef E7470_THREAD_H
#define E7470_THREAD_H

/* ================================================================
 * e7470_thread.h — HT Sibling Pinning & Threading Discipline
 * Dell Latitude E7470 / Intel Core i5-6300U (Skylake-U)
 *
 * Enforces: Rule 19, Rule 20
 *
 * RULE 19: Keep OpenMP loops FLAT — do NOT nest them inside
 *          std::thread wrappers. Flat only.
 *
 * RULE 20: Pin Hyper-Thread siblings on the same physical core
 *          to the same 8KB/8KB memory block split to preserve
 *          L1 locality between the two sibling threads.
 *
 * i5-6300U Physical Topology (2 cores, 4 logical CPUs):
 *   Physical Core 0 → Logical CPUs 0 and 2
 *   Physical Core 1 → Logical CPUs 1 and 3
 *
 * This topology is hardcoded (fixed silicon, not probed at runtime).
 * ================================================================ */

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Hardware Topology Constants ------------------------- */
#define E7470_PHYSICAL_CORE_COUNT   2
#define E7470_LOGICAL_CPU_COUNT     4   /* 2 cores × 2 HT threads */

/* Logical CPU IDs per physical core */
#define E7470_CORE0_HT_A    0           /* physical core 0, first HT thread  */
#define E7470_CORE0_HT_B    2           /* physical core 0, sibling HT thread */
#define E7470_CORE1_HT_A    1           /* physical core 1, first HT thread  */
#define E7470_CORE1_HT_B    3           /* physical core 1, sibling HT thread */

/* Affinity masks for each logical CPU (bitmask of logical CPU index) */
#define E7470_AFFINITY_CPU0     (1u << 0)   /* logical CPU 0 */
#define E7470_AFFINITY_CPU1     (1u << 1)   /* logical CPU 1 */
#define E7470_AFFINITY_CPU2     (1u << 2)   /* logical CPU 2 */
#define E7470_AFFINITY_CPU3     (1u << 3)   /* logical CPU 3 */

/* Affinity masks for each physical core (both HT siblings together) */
#define E7470_AFFINITY_CORE0    (E7470_AFFINITY_CPU0 | E7470_AFFINITY_CPU2)
#define E7470_AFFINITY_CORE1    (E7470_AFFINITY_CPU1 | E7470_AFFINITY_CPU3)

/* ---- Thread Count by Workload Type (BENCHMARK VALIDATED) --
 *
 * The i5-6300U has ONE shared dual-channel memory bus for ALL cores.
 * Measured results (64MB SAXPY, NT stores):
 *   1 thread: 17.80 GB/s  ← single AVX2 core saturates ~52% of bus
 *   4 threads: 14.45 GB/s ← DRAM row-buffer thrashing + MSHR contention
 *
 * More threads on DRAM-bound work = MORE CONTENTION = LOWER throughput.
 *
 * MEMORY-BOUND workload (streaming large arrays > L3, bandwidth limited):
 *   Use E7470_THREADS_MEMORY_BOUND = 1.
 *   One AVX2 core already saturates the memory bus.
 *   Adding threads causes DRAM row-buffer thrashing and MSHR contention.
 *
 * COMPUTE-BOUND workload (tiled to L1/L2, FMA-port limited, not BW limited):
 *   Use E7470_THREADS_COMPUTE_BOUND = 4.
 *   All 4 logical CPUs can run FMA in parallel on cache-resident data
 *   without competing for DRAM bandwidth.
 *
 * MIXED / HETERO (CPU compute + iGPU streaming):
 *   Use E7470_THREADS_HETERO_CPU = 2 (one physical core).
 *   Leave one physical core for OS + iGPU command submission.
 *   iGPU accesses memory through its own GT fabric path — separate
 *   from the CPU L2/L3 hierarchy — so CPU + iGPU together can use
 *   more total system bandwidth than CPU alone without contention.
 * ---------------------------------------------------------------- */
#define E7470_THREADS_MEMORY_BOUND      1   /* saturates DRAM bus alone      */
#define E7470_THREADS_COMPUTE_BOUND     4   /* all logical CPUs, cache-tiled */
#define E7470_THREADS_HETERO_CPU        2   /* reserve 1 core for iGPU cmds  */


/* ---- Thread Pinning API ---------------------------------- */

/*
 * Pin the CALLING thread to a single logical CPU.
 *
 *   physical_core:  0 or 1
 *   ht_sibling:     0 = first HT thread on that core
 *                   1 = sibling HT thread on that core
 *
 * Returns: 0 on success, -1 on failure.
 *
 * Example — pin two sibling threads to physical core 0:
 *   Thread A: e7470_pin_thread(0, 0);  → logical CPU 0
 *   Thread B: e7470_pin_thread(0, 1);  → logical CPU 2
 */
int e7470_pin_thread(int physical_core, int ht_sibling);

/*
 * Pin the calling thread to a specific logical CPU directly.
 *   logical_cpu: 0, 1, 2, or 3
 * Returns: 0 on success, -1 on failure.
 */
int e7470_pin_thread_to_logical(int logical_cpu);

/*
 * Query the logical CPU IDs for a given physical core.
 * Writes the two logical CPU IDs into *cpu_a and *cpu_b.
 */
void e7470_get_ht_siblings(int physical_core, int *cpu_a, int *cpu_b);

/*
 * Verify the calling thread is pinned to exactly ONE logical CPU.
 * Returns 1 if correctly pinned (affinity mask has exactly 1 bit set).
 * Returns 0 if not pinned (will also print a warning to stderr).
 *
 * Call this at startup in debug builds to confirm pinning succeeded.
 */
int e7470_verify_pinning(void);

/*
 * Restore the calling thread to run on ALL logical CPUs (unpin).
 * Use only for the main thread after worker threads are launched.
 * Worker threads should remain pinned for the duration of the run.
 */
void e7470_unpin_thread(void);

/*
 * Print the current thread's affinity mask to stderr.
 * Shows which logical CPUs this thread is allowed to run on.
 */
void e7470_print_affinity(const char *thread_label);

/* ---- OpenMP Discipline Guard ----------------------------- */
/*
 * RULE 19 REMINDER: Do NOT nest these patterns:
 *
 *   WRONG — nested OMP inside std::thread:
 *     std::thread t([](){ #pragma omp parallel for ... });
 *
 *   CORRECT — flat OMP at top level only:
 *     #pragma omp parallel for num_threads(2)
 *     for (int i = 0; i < N; i++) { ... }
 *
 * Nesting creates thread oversubscription on a 2-core chip.
 * The hardware has 2 physical cores × 2 HT = 4 logical threads max.
 * OMP should see the full logical CPU set, not a per-std::thread slice.
 */

#ifdef __cplusplus
}
#endif
#endif /* E7470_THREAD_H */
