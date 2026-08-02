/*
 * e7470_alloc.c — Arena Allocator Implementation
 * Dell Latitude E7470 / Intel Core i5-6300U (Skylake-U)
 *
 * Enforces: Rule 1 (pre-allocate once), Rule 3 (zero-pad to 64B boundary)
 *
 * Compile with MSVC or ICX:
 *   cl /O2 /arch:AVX2 e7470_alloc.c
 *   icx /O2 /arch:AVX2 e7470_alloc.c
 */

#include "../include/e7470_alloc.h"

#include <malloc.h>    /* _aligned_malloc, _aligned_free */
#include <string.h>    /* memset, memcpy */
#include <stdio.h>     /* fprintf, stderr */
#include <assert.h>

/* ---- Internal helpers ------------------------------------ */

/* Sentinel pattern written past the last byte of the slab.
 * Detected on arena_destroy() in debug builds.              */
#define E7470__SENTINEL_MAGIC  0xDEADBEEFCAFEBABEULL

/* Round val up to the next multiple of align (must be power-of-2) */
static size_t e7470__align_up(size_t val, size_t align)
{
    return (val + align - 1u) & ~(align - 1u);
}

/* Returns 1 if x is a power of two (and non-zero). */
static int e7470__is_pow2(size_t x)
{
    return (x != 0u) && ((x & (x - 1u)) == 0u);
}

/* ---- Public API ------------------------------------------ */

int e7470_arena_init(e7470_arena_t *a, size_t size_bytes)
{
    assert(a && "e7470_arena_init: null arena pointer");

    /* Round up to full cache line so the slab boundary is always aligned */
    size_t padded = e7470__align_up(size_bytes, E7470_CACHE_LINE_BYTES);

    /* _aligned_malloc guarantees the base pointer is cache-line aligned. */
    uint8_t *mem = (uint8_t *)_aligned_malloc(padded, E7470_CACHE_LINE_BYTES);
    if (!mem) {
        fprintf(stderr, "[e7470_alloc] FATAL: _aligned_malloc(%zu) failed.\n", padded);
        return -1;
    }

    /*
     * Rule 3: zero the entire slab at init time.
     * This eliminates bounds-check branches in the hot path because
     * any overread past a valid array will see 0, not garbage.
     */
    memset(mem, 0, padded);

    a->base     = mem;
    a->capacity = padded;
    a->offset   = 0;

#ifndef NDEBUG
    /*
     * Write sentinel magic past the last byte.
     * Checked in arena_destroy() to detect buffer overruns.
     */
    if (padded >= sizeof(uint64_t)) {
        a->sentinel_magic = E7470__SENTINEL_MAGIC;
        memcpy(mem + padded - sizeof(uint64_t),
               &a->sentinel_magic,
               sizeof(uint64_t));
    }
    fprintf(stderr, "[e7470_alloc] arena_init: %zu bytes allocated at %p\n",
            padded, (void *)mem);
#endif

    return 0;
}

void *e7470_arena_push_aligned(e7470_arena_t *a, size_t size_bytes, size_t align)
{
    assert(a && a->base && "e7470_arena_push_aligned: arena not initialised");
    assert(e7470__is_pow2(align)  && "align must be a power of 2");
    assert(align >= E7470_CACHE_LINE_BYTES &&
           "align must be >= 64 (cache line size) — smaller alignments violate Rule 3");

    /* Advance the offset to the required alignment boundary */
    size_t aligned_offset = e7470__align_up(a->offset, align);

    /*
     * Rule 3: pad the requested size to the next cache-line boundary.
     * This ensures the NEXT allocation also starts at a 64B boundary
     * without needing to re-align, and eliminates trailing byte reads.
     */
    size_t padded_size = e7470__align_up(size_bytes, E7470_CACHE_LINE_BYTES);

    if (aligned_offset + padded_size > a->capacity) {
        fprintf(stderr,
            "[e7470_alloc] EXHAUSTED: requested %zu bytes "
            "(aligned to %zu, padded to %zu) but only %zu remain "
            "in the arena (capacity=%zu, used=%zu).\n"
            "Increase the size_bytes passed to e7470_arena_init().\n",
            size_bytes, aligned_offset, padded_size,
            a->capacity - aligned_offset, a->capacity, a->offset);
        return NULL;
    }

    void *ptr  = a->base + aligned_offset;
    a->offset  = aligned_offset + padded_size;

    /* Zero the allocation (Rule 3: bounds-check branch elimination) */
    memset(ptr, 0, padded_size);

    return ptr;
}

void e7470_arena_reset(e7470_arena_t *a)
{
    assert(a && a->base && "e7470_arena_reset: arena not initialised");
    /*
     * Reset the bump pointer without freeing or zeroing memory.
     * The next push_aligned call will zero its own region.
     * Call this at the START of each frame/work-unit loop,
     * NOT inside per-item loops. (Rule 1)
     */
    a->offset = 0;
}

void e7470_arena_destroy(e7470_arena_t *a)
{
    if (!a || !a->base) return;

#ifndef NDEBUG
    /* Verify sentinel integrity before freeing */
    if (!e7470_arena_check_sentinel(a)) {
        fprintf(stderr,
            "[e7470_alloc] SENTINEL CORRUPTED at destroy — buffer overrun detected! "
            "A write went past the allocated region into arena guard space.\n");
    }
    fprintf(stderr, "[e7470_alloc] arena_destroy: freeing %zu bytes, "
            "high-water mark was %zu bytes (%.1f%% used).\n",
            a->capacity, a->offset,
            a->capacity > 0 ? (100.0 * (double)a->offset / (double)a->capacity) : 0.0);
#endif

    _aligned_free(a->base);
    a->base     = NULL;
    a->capacity = 0;
    a->offset   = 0;
}

int e7470_arena_check_sentinel(const e7470_arena_t *a)
{
#ifndef NDEBUG
    if (!a || !a->base || a->capacity < sizeof(uint64_t)) return 1;
    uint64_t found = 0;
    memcpy(&found,
           a->base + a->capacity - sizeof(uint64_t),
           sizeof(uint64_t));
    return (found == E7470__SENTINEL_MAGIC) ? 1 : 0;
#else
    (void)a;
    return 1;  /* always OK in release builds */
#endif
}

void e7470_arena_print_stats(const e7470_arena_t *a, const char *label)
{
    if (!a || !a->base) {
        fprintf(stderr, "[e7470_alloc] arena<%s>: not initialised\n",
                label ? label : "?");
        return;
    }
    double pct = (a->capacity > 0)
        ? (100.0 * (double)a->offset / (double)a->capacity)
        : 0.0;

    fprintf(stderr,
        "[e7470_alloc] arena<%s>: "
        "capacity=%zu B  used=%zu B  free=%zu B  (%.1f%% used)\n",
        label ? label : "unnamed",
        a->capacity,
        a->offset,
        a->capacity - a->offset,
        pct);
}
