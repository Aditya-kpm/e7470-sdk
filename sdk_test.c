/*
 * sdk_test.c — Smoke test for E7470 SDK system-wide install
 *
 * Compile (from ANY directory, no path needed):
 *   cl /O2 /arch:AVX2 /I %E7470_SDK_ROOT%\include sdk_test.c
 *        %E7470_SDK_ROOT%\lib\e7470_cpu.lib
 *
 * Expected output:
 *   [e7470 sdk] arena init ok  (256 MB slab)
 *   [e7470 sdk] alloc ok       (float buffer, 64B aligned)
 *   [e7470 sdk] reduce8 ok     dot = 262144.000000  (N=4096 * 64 = 262144 ones)
 *   [e7470 sdk] SDK v1.0.0 - ALL TESTS PASSED
 */

#include "e7470.h"
#include <stdio.h>
#include <math.h>

#define TEST_N  (4096 * 64)   /* multiple of 64 — required by E7470_REDUCE8_STEP */

int main(void)
{
    /* ---- Test 1: Arena allocator (Rule 1, 3) ---- */
    e7470_arena_t arena;
    if (e7470_arena_init(&arena, 256 * 1024 * 1024) != 0) {
        fprintf(stderr, "FAIL: arena init\n");
        return 1;
    }
    printf("[e7470 sdk] arena init ok  (256 MB slab)\n");

    float *a = e7470_arena_push_floats(&arena, TEST_N);
    float *b = e7470_arena_push_floats(&arena, TEST_N);
    if (!a || !b) {
        fprintf(stderr, "FAIL: alloc\n");
        return 1;
    }

    /* Verify 64-byte alignment (Rule 3) */
    if (((size_t)a % E7470_CACHE_LINE_BYTES) != 0 ||
        ((size_t)b % E7470_CACHE_LINE_BYTES) != 0) {
        fprintf(stderr, "FAIL: alignment (got %p, %p)\n", (void*)a, (void*)b);
        return 1;
    }
    printf("[e7470 sdk] alloc ok       (float buffer at %p, 64B aligned)\n", (void*)a);

    /* ---- Test 2: 8-accumulator AVX2 reduction (Rules 4, 5, 6) ---- */
    /* Fill both arrays with 1.0 → dot product should equal TEST_N */
    for (size_t i = 0; i < TEST_N; i++) { a[i] = 1.0f; b[i] = 1.0f; }

    E7470_REDUCE8_DECLARE(dot);
    for (size_t i = 0; i < TEST_N; i += 64) {
        /* Prefetch ahead (Rule 9) */
        E7470_PREFETCH_F32(a + i, E7470_PREFETCH_DIST_DEFAULT * 8);
        E7470_PREFETCH_F32(b + i, E7470_PREFETCH_DIST_DEFAULT * 8);
        /* 8-accumulator FMA step (Rule 5) */
        E7470_REDUCE8_STEP(dot, a + i, b + i);
    }
    float result = E7470_REDUCE8_FOLD(dot);

    float expected = (float)TEST_N;
    if (fabsf(result - expected) > 0.5f) {
        fprintf(stderr, "FAIL: reduce8 result=%.2f expected=%.2f\n", result, expected);
        return 1;
    }
    printf("[e7470 sdk] reduce8 ok     dot = %f  (expected %.0f)\n", result, expected);

    /* ---- Test 3: Power constants accessible ---- */
    printf("[e7470 sdk] constants ok   sustained=%.0fMHz, BW=%.1fGB/s, L1tile=%u floats\n",
           (float)E7470_SUSTAINED_CLOCK_MHZ,
           (double)E7470_SUSTAINED_BW_GBS,
           E7470_L1_TILE_FLOATS);

    /* ---- Cleanup ---- */
    e7470_arena_destroy(&arena);

    printf("[e7470 sdk] SDK v%s - ALL TESTS PASSED\n", E7470_SDK_VERSION_STR);
    return 0;
}
