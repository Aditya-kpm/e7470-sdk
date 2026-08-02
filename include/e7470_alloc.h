#pragma once
#ifndef E7470_ALLOC_H
#define E7470_ALLOC_H

#include <stddef.h>
#include <stdint.h>
#include "e7470_power.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ================================================================
 * e7470_alloc.h — Arena Allocator
 * Dell Latitude E7470 / Intel Core i5-6300U (Skylake-U)
 *
 * Enforces: Rule 1, Rule 3
 *
 * RULE 1:  Pre-allocate ALL buffers ONCE at startup as flat,
 *          contiguous, aligned arrays. NEVER allocate inside a
 *          per-frame, per-iteration, or per-kernel-launch loop.
 *
 * RULE 3:  Zero-pad array/buffer boundaries to 64B cache-line
 *          boundaries to eliminate bounds-check branches in the
 *          hot path.
 *
 * THERE IS NO e7470_free().
 * That API does not exist. You cannot accidentally free per-frame.
 * ================================================================ */

typedef struct {
    uint8_t *base;       /* start of the pre-allocated slab            */
    size_t   capacity;   /* total usable bytes                          */
    size_t   offset;     /* bump pointer (current allocation watermark) */
#ifndef NDEBUG
    uint64_t sentinel_magic; /* overrun detection in debug builds       */
#endif
} e7470_arena_t;

/* ---- Lifecycle -------------------------------------------- */

/*
 * Allocate the backing slab ONCE at program startup.
 *   size_bytes: total bytes the arena needs across the entire run.
 *               Round generously — the arena does not grow.
 * Returns:  0 on success.
 *          -1 on allocation failure (out of system memory).
 *
 * The slab is 64-byte aligned and zero-initialised (Rule 3).
 */
int e7470_arena_init(e7470_arena_t *a, size_t size_bytes);

/*
 * Reset the bump pointer to zero WITHOUT freeing memory.
 * Call at the start of each frame/work-unit loop — never per-allocation.
 * Memory is NOT zeroed on reset (intentional — avoid redundant memset).
 */
void e7470_arena_reset(e7470_arena_t *a);

/*
 * Release the backing slab. Call only at program shutdown.
 * In debug builds, checks for sentinel corruption before freeing.
 */
void e7470_arena_destroy(e7470_arena_t *a);

/* ---- Allocation ------------------------------------------- */

/*
 * Bump-pointer allocation with explicit alignment.
 *
 *   size_bytes: bytes to allocate.
 *   align:      must be a power-of-2 and >= 64 (cache-line size).
 *
 * The returned region is zero-initialised and padded to the next
 * 64B boundary (Rule 3: eliminates bounds-check branches).
 *
 * Returns NULL if the arena is exhausted (triggers an error print
 * in debug builds). In that case, increase the size in arena_init.
 */
void *e7470_arena_push_aligned(e7470_arena_t *a, size_t size_bytes, size_t align);

/*
 * Convenience: allocate a cache-line-aligned float array of `count` elements.
 * This is the standard way to get a float buffer in E7470 code.
 */
static inline float *e7470_arena_push_floats(e7470_arena_t *a, size_t count)
{
    return (float *)e7470_arena_push_aligned(
        a, count * sizeof(float), E7470_CACHE_LINE_BYTES);
}

/*
 * Convenience: allocate a cache-line-aligned int32 array of `count` elements.
 */
static inline int32_t *e7470_arena_push_i32(e7470_arena_t *a, size_t count)
{
    return (int32_t *)e7470_arena_push_aligned(
        a, count * sizeof(int32_t), E7470_CACHE_LINE_BYTES);
}

/*
 * Convenience: allocate a cache-line-aligned uint8 array of `count` elements.
 */
static inline uint8_t *e7470_arena_push_bytes(e7470_arena_t *a, size_t count)
{
    return (uint8_t *)e7470_arena_push_aligned(
        a, count * sizeof(uint8_t), E7470_CACHE_LINE_BYTES);
}

/* ---- Debug ------------------------------------------------ */

/*
 * Returns 1 if the sentinel byte-pattern past the arena end is intact.
 * Returns 0 if a buffer overrun has corrupted it.
 * Always returns 1 in release builds (NDEBUG defined).
 */
int e7470_arena_check_sentinel(const e7470_arena_t *a);

/*
 * Print arena usage statistics to stderr.
 * Shows: total capacity, bytes used, bytes free, % utilisation.
 */
void e7470_arena_print_stats(const e7470_arena_t *a, const char *label);

#ifdef __cplusplus
}
#endif
#endif /* E7470_ALLOC_H */
