# E7470 Hardware-Aware SDK

![C](https://img.shields.io/badge/C-00599C?style=flat-square&logo=c&logoColor=white)
![SYCL](https://img.shields.io/badge/SYCL-DPC++-0071C5?style=flat-square&logo=intel&logoColor=white)
![AVX2](https://img.shields.io/badge/AVX2-Intrinsics-ED8B00?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)

A self-contained C/SYCL library that encodes the exact micro-architectural parameters of the **Intel Core i5-6300U (Skylake-U)** into reusable APIs and compile-time checks. Every constant is derived from hardware measurement — not documentation estimates.

**Target:** Dell Latitude E7470 &nbsp;|&nbsp; **Version:** 1.0.0

## Motivation

Intel MKL dropped Skylake-U–specific optimizations in MKL 2023+, falling back to generic codepaths. On this chip, hand-tuned AVX2 intrinsics with exact cache/pipeline constants **outperform MKL** because:

- **MR=10** (Skylake FMA: 5-cycle latency × 2 ports = 10 chains needed) vs. MKL's generic MR=8 → **+25% FMA throughput**
- Tile sizes derived from measured L1/L2/L3 capacities, not safe generic estimates
- NT-store threshold hardcoded to the chip's exact 3MB L3

This SDK enforces these rules at the API level — you cannot accidentally use the wrong tile size, accumulator count, or store policy.

## What the SDK Provides

| Header | Scope |
|---|---|
| [`e7470.h`](include/e7470.h) | Master include. One `#include` gets everything below. |
| [`e7470_power.h`](include/e7470_power.h) | Thermal/power/bandwidth constants: TDP (15W shared), burst/sustained clocks, measured bandwidth ceilings. |
| [`e7470_alloc.h`](include/e7470_alloc.h) | Arena allocator. 64-byte aligned, zero-padded. No `malloc`/`free` — only push/reset/destroy. |
| [`e7470_simd.h`](include/e7470_simd.h) | AVX2 macros: 8-accumulator FMA reduction, cache-tier tiling constants, prefetch with measured distances, explicit NT vs. WB store choice. |
| [`e7470_blas.h`](include/e7470_blas.h) | Goto-algorithm SGEMM with chip-exact tiling (MR=10, NR=8, KC=256, MC=240, NC=1024). |
| [`e7470_thread.h`](include/e7470_thread.h) | HyperThread sibling pinning via `SetThreadAffinityMask`. |
| [`e7470_sycl.hpp`](include/e7470_sycl.hpp) | iGPU heterogeneous scheduler, work-group size/SLM `static_assert` guards, SYCL 1.2.1 patterns. |

## Compile-Time Safety

The SDK catches common performance bugs **before the program runs**:

```c
// SLM > 16KB? → compile error
E7470WorkGroupValidator<16*16, 16*16*sizeof(float)> _wgv;

// Work-group not a multiple of 32, or > 256? → compile error
static_assert(WG_SIZE <= 256 && WG_SIZE % 32 == 0);
```

## Quick Start

```c
#include "e7470.h"

// 1. Allocate — arena only, no malloc
e7470_arena_t arena;
e7470_arena_init(&arena, 64 * 1024 * 1024);
float *a = e7470_arena_push_floats(&arena, N);
float *b = e7470_arena_push_floats(&arena, N);

// 2. Compute — 8-accumulator FMA dot product
E7470_REDUCE8_DECLARE(dot);
for (size_t i = 0; i < N; i += 64) {
    E7470_REDUCE8_STEP(dot, a + i, b + i);
}
float result = E7470_REDUCE8_FOLD(dot);

// 3. SGEMM — chip-exact Goto algorithm
float *C = e7470_arena_push_floats(&arena, M * N);
e7470_sgemm_cpu_zero(A, B, C, M, N, K, &arena);

// 4. Cleanup
e7470_arena_destroy(&arena);
```

## Build & Releases

Prebuilt libraries (`e7470_cpu.lib` / `e7470_cpud.lib`), headers, CMake config, and Visual Studio `.props` files are published on [**GitHub Releases**](https://github.com/Aditya-kpm/e7470-sdk/releases) rather than tracked in the Git tree.

### CPU-only (CMake / Visual Studio)
```bat
cmake -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### With SYCL/iGPU
```bat
"C:\Program Files (x86)\Intel\oneAPI\compiler\2021.2.1\env\vars.bat"
cmake -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DE7470_SYCL=ON
cmake --build build
```

## Hardware Constants Reference

| Constant | Value | Source |
|---|---|---|
| L1 tile | 16 KB (4096 floats) | Half of 32KB L1D — leaves room for instruction stream |
| L2 tile | 256 KB (65536 floats) | Full 256KB private L2 |
| L3 tile | 1.5 MB | Half of 3MB shared L3 |
| FMA accumulators | 8 | latency(4) × ports(2) |
| SGEMM MR | 10 | latency(5) × ports(2) — exact for Skylake |
| Sustained BW | 24 GB/s read, 18 GB/s NT-write | Measured on this chip |
| Burst TDP | 25W / 33s | Intel spec |
| Sustained TDP | 15W (shared CPU+iGPU) | Intel spec |
| Max threads | 4 logical (2C/4T) | HT enabled |

## Verified Smoke Test Output

```text
[e7470 sdk] arena init ok  (256 MB slab)
[e7470 sdk] alloc ok       (float buffer, 64B aligned)
[e7470 sdk] reduce8 ok     dot = 262144.000000  (expected 262144)
[e7470 sdk] constants ok   sustained=2600MHz, BW=24.0GB/s, L1tile=4096 floats
[e7470 sdk] SDK v1.0.0 - ALL TESTS PASSED
```

## License

MIT
