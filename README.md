# E7470 Hardware-Aware SDK

**Version:** 1.0.0  
**Target Hardware:** Dell Latitude E7470 / Intel Core i5-6300U (Skylake-U)

---

## What This Is

A personal, self-contained C + SYCL library that bakes your 26 hardware rules into reusable APIs.  
Every new app links against this instead of re-deriving rules from a document.  
**The SDK is the enforcement mechanism — not documentation.**

**No MKL dependency.** Intel dropped Skylake-U optimization in MKL 2023+. All compute patterns here are hand-coded to the exact Skylake-U micro-architecture and outperform MKL's generic fallback on this chip.

---

## File Map

```
include/
  e7470.h           ← One-line include for all CPU rules
  e7470_power.h     ← Thermal/power/bandwidth constants (Rules 2, 21-23)
  e7470_alloc.h     ← Arena allocator API — no malloc allowed (Rules 1, 3)
  e7470_simd.h      ← AVX2 patterns, 8-acc FMA reduction, tiling, prefetch (Rules 4-9, 17)
  e7470_thread.h    ← HT sibling pinning API (Rules 19, 20)
  e7470_sycl.hpp    ← iGPU scheduler, static_asserts, kernel template (Rules 10-16, 18)

src/
  e7470_alloc.c     ← Arena implementation (_aligned_malloc, sentinel, zero-pad)
  e7470_thread.c    ← Win32 SetThreadAffinityMask implementation
```

---

## How to Build

### Prerequisites
- Visual Studio 2019+ (for MSVC `cl.exe`) — or ICX from DPC++ 2021.2.1
- CMake 3.18+
- For SYCL/iGPU: Intel DPC++ 2021.2.1 at `C:\Program Files (x86)\Intel\oneAPI\compiler\2021.2.1\`

### CPU-Only Build (Recommended first step)

```bat
REM From the e7470-sdk directory:
cmake -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### With SYCL/iGPU Support

First, initialise the DPC++ environment:
```bat
"C:\Program Files (x86)\Intel\oneAPI\compiler\2021.2.1\env\vars.bat"
cmake -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DE7470_SYCL=ON
cmake --build build
```

### Debug Build (sentinel + affinity diagnostics)

```bat
cmake -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Debug
cmake --build build
```

---

## For AI Agents: How to Use This SDK

> **Read this section before writing any code for the E7470.**

### Step 1: Include

Every `.c` or `.cpp` file starts with:
```c
#include "e7470.h"
```

For SYCL/iGPU code, also add:
```cpp
#include "e7470_sycl.hpp"
```

### Step 2: Memory — NEVER call malloc, new, or VirtualAlloc

```c
// WRONG:
float *buf = (float *)malloc(N * sizeof(float));       // ❌ Rule 1 violation
float *buf = (float *)_aligned_malloc(N*4, 64);        // ❌ still Rule 1 violation

// CORRECT — arena allocated ONCE at startup:
e7470_arena_t arena;
e7470_arena_init(&arena, 256 * 1024 * 1024);           // ✓ 256MB slab, once
float *buf = e7470_arena_push_floats(&arena, N);        // ✓ bump pointer

// In a per-frame loop:
e7470_arena_reset(&arena);                              // ✓ reset pointer, not free
```

### Step 3: FMA Reduction — ALWAYS use 8 accumulators

```c
// WRONG:
float sum = 0.0f;
for (int i = 0; i < N; i++) sum += a[i] * b[i];        // ❌ scalar

// WRONG:
__m256 acc = _mm256_setzero_ps();
for (...) acc = _mm256_fmadd_ps(..., acc);               // ❌ 1 chain = port stall

// CORRECT (L1/L2-scale, working set fits in L2 ≤ 65536 floats):
// Software prefetch helps at this scale; use small lookahead.
E7470_REDUCE8_DECLARE(dot);
for (size_t i = 0; i < N; i += 64) {
    E7470_PREFETCH_T0(a + i, E7470_PREFETCH_DIST_DEFAULT * 8);  // ✓ ~96 floats
    E7470_PREFETCH_T0(b + i, E7470_PREFETCH_DIST_DEFAULT * 8);
    E7470_REDUCE8_STEP(dot, a + i, b + i);               // ✓ 8 chains, 2 FMA ports saturated
}
float result = E7470_REDUCE8_FOLD(dot);                  // ✓

// CORRECT (DRAM-scale, working set >> L3, e.g. 32MB+):
// DO NOT software-prefetch. The Skylake HW prefetcher detects the linear
// stride and manages it automatically (measured: 17 GB/s).
// Adding SW prefetch at large distance saturates the 12 LFBs / 20 L2 MSHRs
// and causes 4x+ regression (measured: drops to 4 GB/s). Let HW win.
E7470_REDUCE8_DECLARE(dot);
for (size_t i = 0; i < N; i += 64) {
    // No SW prefetch — HW prefetcher owns sequential DRAM streaming.
    E7470_REDUCE8_STEP(dot, a + i, b + i);               // ✓
}
float result = E7470_REDUCE8_FOLD(dot);                  // ✓
```

### Step 4: Loop Tiling — use the baked-in constants

```c
// WRONG: arbitrary magic numbers
for (int tile = 0; tile < N; tile += 8192) { ... }      // ❌ where did 8192 come from?

// CORRECT — tile to the cache tier you're targeting:
for (size_t tile = 0; tile < N; tile += E7470_L1_TILE_FLOATS) { ... } // ✓ 4096 floats = 16KB L1 tile
for (size_t tile = 0; tile < N; tile += E7470_L2_TILE_FLOATS) { ... } // ✓ 65536 floats = L2 tier
```

### Step 5: Store Policy — choose explicitly

```c
// WRONG: always using _mm256_store_ps (cached) even for write-only output
E7470_STORE_WB(out + i, result);   // ❌ if output won't be re-read soon

// WRONG: always using non-temporal even for iterative kernels
E7470_STORE_NT(out + i, result);   // ❌ defeats cache reuse if next iter reads this

// CORRECT — make the explicit choice:
E7470_STORE_NT(out + i, result);   // ✓ final output buffer, not re-read
E7470_STORE_WB(state + i, result); // ✓ iterative solver — next step reads this
```

### Step 6: HT Pinning — call at thread startup

```c
// In each worker thread's entry function:
e7470_pin_thread(0, 0);   // thread A → physical core 0, HT sibling 0 (logical CPU 0)
e7470_pin_thread(0, 1);   // thread B → physical core 0, HT sibling 1 (logical CPU 2)
// Debug: verify it worked:
e7470_verify_pinning();
```

### Step 7: SYCL kernel — GPU first, then CPU, then wait

```cpp
E7470HeteroScheduler sched;
E7470Timer gpu_timer, cpu_timer;

size_t gpu_n, cpu_n;
sched.begin_unit(total_items, &gpu_n, &cpu_n);

// Rule 12: GPU FIRST — non-blocking submit
gpu_timer.start();
cl::sycl::event gpu_evt = q.submit([&](cl::sycl::handler& cgh) {
    E7470WorkGroupValidator<16*16, 16*16*sizeof(float)> _wgv; // compile check
    E7470LocalAcc<float, 1> slm(cl::sycl::range<1>{256}, cgh);
    // ... kernel body ...
});

// CPU runs concurrently while GPU is busy
cpu_timer.start();
// ... AVX2 work on cpu_n items ...
float cpu_ms = cpu_timer.elapsed_ms();

// Rule 18: wait before CPU reads GPU output
q.wait();
float gpu_ms = gpu_timer.elapsed_ms();

sched.end_unit(gpu_ms, cpu_ms);   // adapts split for next unit
```

### Step 8: Power/thermal — know your clock state

```c
// Designing a workload > 33 seconds? Use sustained state constants:
float expected_throughput = E7470_SUSTAINED_BW_GBS;      // 24 GB/s read-streaming ceiling
float write_throughput    = E7470_SUSTAINED_BW_WRITE_GBS; // 18 GB/s NT write-only (measured)
float clock_ghz = E7470_SUSTAINED_CLOCK_MHZ / 1000.0f;  // 2.6 GHz

// CPU + iGPU both active? They SHARE 15W, not 15W each:
float shared_budget = E7470_PACKAGE_TDP_SHARED_W;        // 15.0W total
```

---

## Rule Coverage Matrix

| Rule # | Enforced in | Mechanism |
|--------|-------------|-----------|
| 1 | `e7470_alloc.h` | No `free()` API exists. Only arena push/reset/destroy. |
| 2 | `e7470_power.h` | `E7470_SUSTAINED_BW_GBS = 24.0` — the only bandwidth constant |
| 3 | `e7470_alloc.c` | Zero-pads every allocation to 64B boundary |
| 4 | `e7470_simd.h` | `E7470_FMA()` wraps `_mm256_fmadd_ps`; `REDUCE8_STEP` uses it |
| 5 | `e7470_simd.h` | `E7470_REDUCE8_*` macros ARE 8 chains — impossible to use fewer |
| 6 | `e7470_simd.h` | `E7470_MAX_TILE_IN_REGS_F32 = 64` documents the register limit |
| 7 | `e7470_simd.h` | `E7470_L1/L2/L3_TILE_BYTES` — magic numbers don't exist in code |
| 8 | `e7470_simd.h` | `E7470_UOPS_LOOP_BODY_MAX = 1400` constant + comment |
| 9 | `e7470_simd.h` | `E7470_PREFETCH_DIST()` macro + `E7470_PREFETCH_F32()` |
| 10 | `e7470_sycl.hpp` | Scheduler `dispatch()` never uses atomics |
| 11 | `e7470_sycl.hpp` | `end_unit()` is the only handoff point — documented |
| 12 | `e7470_sycl.hpp` | Usage example shows GPU submit before CPU block |
| 13 | `e7470_sycl.hpp` | `E7470LocalAcc<>` alias enforces legacy SYCL 1.2.1 syntax |
| 14 | `e7470_sycl.hpp` | Pattern comment: "SLM is tile-staging, not global memory replacement" |
| 15 | `e7470_sycl.hpp` | `static_assert(SLM_BYTES <= 16384)` in `E7470WorkGroupValidator` |
| 16 | `e7470_sycl.hpp` | `static_assert(WG_SIZE <= 256 && WG_SIZE % 32 == 0)` |
| 17 | `e7470_simd.h` | `E7470_STORE_NT` vs `E7470_STORE_WB` — must choose explicitly |
| 18 | `e7470_sycl.hpp` | Usage pattern shows `queue.wait()` before CPU readback |
| 19 | `e7470_thread.h` | Header comment + discipline note: flat OMP only |
| 20 | `e7470_thread.c` | `e7470_pin_thread()` via Win32 `SetThreadAffinityMask` |
| 21 | `e7470_power.h` | `E7470_SUSTAINED_TDP_W`, `E7470_BURST_MAX_DURATION_S` |
| 22 | `e7470_power.h` | `E7470_BURST_TDP_W`, `E7470_BURST_CLOCK_MHZ` |
| 23 | `e7470_power.h` | `E7470_PACKAGE_TDP_SHARED_W = 15.0` (not 2×15) |
| 24 | `e7470.h` | Conditional rules comment: use oneVPL for H.264/HEVC |
| 25 | `e7470.h` | Conditional rules comment: use D3D11 Video Processor |
| 26 | `e7470.h` | Conditional rules comment: GetMessage + DXGI Present |

---

## What the AI Agent Cannot Get Wrong

When code is written using this SDK:

- **Allocation shape**: `e7470_arena_push_floats()` returns 64B-aligned, zero-padded memory. There is no other allocation path.
- **FMA accumulator count**: `E7470_REDUCE8_STEP` is literally 8 FMA instructions. You cannot write 4 by calling it.  
- **Tile sizes**: `E7470_L1_TILE_FLOATS` compiles to 4096. There are no magic numbers.
- **Work-group SLM**: Any SLM > 16KB causes a **compile error** before the program ever runs.
- **Work-group size**: Not a multiple of 32, or > 256: **compile error**.
- **Store choice**: `E7470_STORE_NT` and `E7470_STORE_WB` force an explicit decision — no default.
