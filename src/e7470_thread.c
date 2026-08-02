/*
 * e7470_thread.c — HT Sibling Pinning Implementation (Win32)
 * Dell Latitude E7470 / Intel Core i5-6300U (Skylake-U)
 *
 * Enforces: Rule 20 (HT sibling pinning for L1 locality)
 *
 * Compile with MSVC or ICX:
 *   cl /O2 e7470_thread.c
 *   icx /O2 e7470_thread.c
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <assert.h>

#include "../include/e7470_thread.h"

/* Portable popcount: count set bits in a 64-bit value.
 * Simple implementation — only called once per verify_pinning() call,
 * so no performance concern. Avoids compiler-specific intrinsic headers. */
static int e7470__popcnt64(unsigned long long x)
{
    int count = 0;
    while (x) { count += (int)(x & 1u); x >>= 1; }
    return count;
}

/*
 * Static HT topology table for the i5-6300U.
 *
 * i5-6300U (Skylake-U, 2 physical cores, 4 logical CPUs):
 *   Physical core 0 → logical CPUs 0 (HT-A) and 2 (HT-B)
 *   Physical core 1 → logical CPUs 1 (HT-A) and 3 (HT-B)
 *
 * This is hardcoded from the CHIPSEC scan — no runtime probing needed.
 * The hardware topology is fixed silicon; it does not change at runtime.
 * If BIOS SMT is disabled, only {0,1} will be active, but pinning to
 * {0,2}/{1,3} will still be accepted (mask just won't be used for HT-B).
 */
static const int s_ht_map[E7470_PHYSICAL_CORE_COUNT][2] = {
    { E7470_CORE0_HT_A, E7470_CORE0_HT_B },   /* physical core 0 → logical 0, 2 */
    { E7470_CORE1_HT_A, E7470_CORE1_HT_B },   /* physical core 1 → logical 1, 3 */
};

/* ---- Internal helper ------------------------------------- */

static int e7470__set_affinity_mask(DWORD_PTR mask)
{
    HANDLE hThread = GetCurrentThread();
    DWORD_PTR prev = SetThreadAffinityMask(hThread, mask);
    if (prev == 0) {
        fprintf(stderr,
            "[e7470_thread] SetThreadAffinityMask(0x%llx) failed (Win32 error %lu).\n",
            (unsigned long long)mask, GetLastError());
        return -1;
    }
    return 0;
}

/* ---- Public API ------------------------------------------ */

int e7470_pin_thread(int physical_core, int ht_sibling)
{
    if (physical_core < 0 || physical_core >= E7470_PHYSICAL_CORE_COUNT) {
        fprintf(stderr,
            "[e7470_thread] e7470_pin_thread: invalid physical_core=%d "
            "(must be 0 or 1 for i5-6300U).\n", physical_core);
        return -1;
    }
    if (ht_sibling < 0 || ht_sibling > 1) {
        fprintf(stderr,
            "[e7470_thread] e7470_pin_thread: invalid ht_sibling=%d "
            "(must be 0 or 1).\n", ht_sibling);
        return -1;
    }

    int logical_cpu     = s_ht_map[physical_core][ht_sibling];
    DWORD_PTR mask      = (DWORD_PTR)1 << logical_cpu;

#ifndef NDEBUG
    fprintf(stderr,
        "[e7470_thread] Pinning thread to physical_core=%d, ht_sibling=%d "
        "→ logical_cpu=%d (mask=0x%llx)\n",
        physical_core, ht_sibling, logical_cpu, (unsigned long long)mask);
#endif

    return e7470__set_affinity_mask(mask);
}

int e7470_pin_thread_to_logical(int logical_cpu)
{
    if (logical_cpu < 0 || logical_cpu >= E7470_LOGICAL_CPU_COUNT) {
        fprintf(stderr,
            "[e7470_thread] e7470_pin_thread_to_logical: invalid logical_cpu=%d "
            "(must be 0-3 for i5-6300U).\n", logical_cpu);
        return -1;
    }

    DWORD_PTR mask = (DWORD_PTR)1 << logical_cpu;
    return e7470__set_affinity_mask(mask);
}

void e7470_get_ht_siblings(int physical_core, int *cpu_a, int *cpu_b)
{
    if (physical_core < 0 || physical_core >= E7470_PHYSICAL_CORE_COUNT) {
        if (cpu_a) *cpu_a = -1;
        if (cpu_b) *cpu_b = -1;
        return;
    }
    if (cpu_a) *cpu_a = s_ht_map[physical_core][0];
    if (cpu_b) *cpu_b = s_ht_map[physical_core][1];
}

int e7470_verify_pinning(void)
{
    HANDLE    hProcess = GetCurrentProcess();
    HANDLE    hThread  = GetCurrentThread();
    DWORD_PTR process_mask, system_mask;

    if (!GetProcessAffinityMask(hProcess, &process_mask, &system_mask)) {
        fprintf(stderr,
            "[e7470_thread] GetProcessAffinityMask failed (Win32 error %lu).\n",
            GetLastError());
        return 0;
    }

    /*
     * Retrieve the thread's current affinity mask via a round-trip:
     * SetThreadAffinityMask returns the PREVIOUS mask, so we save it,
     * then restore it. This is the only reliable Win32 way to read the
     * thread affinity mask without a separate API call.
     */
    DWORD_PTR current = SetThreadAffinityMask(hThread, process_mask);
    if (current == 0) {
        fprintf(stderr,
            "[e7470_thread] SetThreadAffinityMask round-trip failed "
            "(Win32 error %lu).\n", GetLastError());
        return 0;
    }
    /* Restore immediately */
    SetThreadAffinityMask(hThread, current);

    /*
     * A correctly pinned thread has exactly ONE bit set in its affinity mask.
     * If current has more than one bit, the thread is not pinned to a single CPU.
     */
    int is_single_cpu = (current != 0) && ((current & (current - 1)) == 0);

    if (!is_single_cpu) {
        fprintf(stderr,
            "[e7470_thread] WARNING: thread affinity mask = 0x%llx "
            "(%d CPUs allowed). Thread is NOT pinned to a single logical CPU. "
            "Call e7470_pin_thread() before entering the hot loop.\n",
            (unsigned long long)current,
            e7470__popcnt64(current));
    }
#ifndef NDEBUG
    else {
        /* Identify which logical CPU */
        int logical = 0;
        DWORD_PTR tmp = current;
        while (tmp >>= 1) logical++;
        fprintf(stderr,
            "[e7470_thread] Thread correctly pinned to logical CPU %d "
            "(physical core %d, HT sibling %d).\n",
            logical,
            (logical == 0 || logical == 2) ? 0 : 1,
            (logical == 0 || logical == 1) ? 0 : 1);
    }
#endif

    return is_single_cpu ? 1 : 0;
}

void e7470_unpin_thread(void)
{
    HANDLE    hProcess = GetCurrentProcess();
    HANDLE    hThread  = GetCurrentThread();
    DWORD_PTR process_mask, system_mask;

    if (GetProcessAffinityMask(hProcess, &process_mask, &system_mask)) {
        SetThreadAffinityMask(hThread, process_mask);
    }
}

void e7470_print_affinity(const char *thread_label)
{
    HANDLE    hProcess = GetCurrentProcess();
    HANDLE    hThread  = GetCurrentThread();
    DWORD_PTR process_mask, system_mask;

    if (!GetProcessAffinityMask(hProcess, &process_mask, &system_mask)) {
        fprintf(stderr, "[e7470_thread] <%s> GetProcessAffinityMask failed.\n",
                thread_label ? thread_label : "?");
        return;
    }

    DWORD_PTR current = SetThreadAffinityMask(hThread, process_mask);
    if (current == 0) return;
    SetThreadAffinityMask(hThread, current); /* restore */

    fprintf(stderr, "[e7470_thread] <%s> affinity mask = 0x%llx [ ",
            thread_label ? thread_label : "?",
            (unsigned long long)current);

    for (int i = 0; i < E7470_LOGICAL_CPU_COUNT; i++) {
        if (current & ((DWORD_PTR)1 << i)) {
            fprintf(stderr, "CPU%d ", i);
        }
    }
    fprintf(stderr, "]\n");
}
