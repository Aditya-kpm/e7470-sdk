# E7470 Hardware-Aware SDK

A self-contained C/SYCL library encoding the measured micro-architectural parameters of the Intel Core i5-6300U (Skylake-U) into reusable APIs and compile-time checks.

Target: Dell Latitude E7470 | Version: 1.0.0

## Motivation

Intel MKL dropped Skylake-U-specific optimizations in MKL 2023+, falling back to generic codepaths. Hand-tuned AVX2 intrinsics parameterized with measured cache and pipeline constants improve throughput on this CPU:

- `MR=10` (Skylake FMA: 5-cycle latency x 2 ports = 10 chains) vs. generic `MR=8` (+25% FMA throughput)
- Tile sizes derived from measured L1/L2/L3 capacities rather than generic estimates
- Non-temporal store threshold fixed to the chip's 3 MB L3 capacity

The SDK enforces these constraints through header constants and compile-time assertions.

## Headers

| Header | Scope |
|---|---|
| [`e7470.h`](include/e7470.h) | Master include pulling in all SDK headers below. |
| [`e7470_power.h`](include/e7470_power.h) | Thermal/power/bandwidth constants: 15 W shared TDP, burst/sustained clocks, measured bandwidth ceilings. |
| [`e7470_alloc.h`](include/e7470_alloc.h) | Arena allocator: 64-byte aligned, zero-padded, push/reset/destroy only. |
| [`e7470_simd.h`](include/e7470_simd.h) | AVX2 macros: 8-accumulator FMA reduction, cache-tier tiling constants, prefetch distances, explicit NT vs. WB stores. |
| [`e7470_blas.h`](include/e7470_blas.h) | Goto-algorithm SGEMM with chip-specific tiling (`MR=10`, `NR=8`, `KC=256`, `MC=240`, `NC=1024`). |
| [`e7470_thread.h`](include/e7470_thread.h) | HyperThread sibling pinning via `SetThreadAffinityMask`. |
| [`e7470_sycl.hpp`](include/e7470_sycl.hpp) | iGPU heterogeneous scheduler, work-group size and SLM `static_assert` guards, SYCL 1.2.1 patterns. |

## Compile-Time Checks

```c
// Fails to compile if SLM exceeds 16 KB
E7470WorkGroupValidator<16*16, 16*16*sizeof(float)> _wgv;

// Fails to compile if work-group size is > 256 or not a multiple of 32
static_assert(WG_SIZE <= 256 && WG_SIZE % 32 == 0);
```

## Quick Start

```c
#include "e7470.h"

e7470_arena_t arena;
e7470_arena_init(&arena, 64 * 1024 * 1024);
float *a = e7470_arena_push_floats(&arena, N);
float *b = e7470_arena_push_floats(&arena, N);

E7470_REDUCE8_DECLARE(dot);
for (size_t i = 0; i < N; i += 64) {
    E7470_REDUCE8_STEP(dot, a + i, b + i);
}
float result = E7470_REDUCE8_FOLD(dot);

float *C = e7470_arena_push_floats(&arena, M * N);
e7470_sgemm_cpu_zero(A, B, C, M, N, K, &arena);

e7470_arena_destroy(&arena);
```

## Build and Releases

Prebuilt libraries (`e7470_cpu.lib` / `e7470_cpud.lib`), headers, CMake config, and Visual Studio `.props` files are published on [GitHub Releases](https://github.com/Aditya-kpm/e7470-sdk/releases).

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
| L1 tile | 16 KB (4096 floats) | Half of 32 KB L1D |
| L2 tile | 256 KB (65536 floats) | Full 256 KB private L2 |
| L3 tile | 1.5 MB | Half of 3 MB shared L3 |
| FMA accumulators | 8 | latency (4) x ports (2) |
| SGEMM MR | 10 | latency (5) x ports (2) for Skylake |
| Sustained BW | 24 GB/s read, 18 GB/s NT-write | Measured on target hardware |
| Burst TDP | 25 W / 33 s | Intel spec |
| Sustained TDP | 15 W (shared CPU+iGPU) | Intel spec |
| Max threads | 4 logical (2C/4T) | HT enabled |

## Smoke Test Output

```text
[e7470 sdk] arena init ok  (256 MB slab)
[e7470 sdk] alloc ok       (float buffer, 64B aligned)
[e7470 sdk] reduce8 ok     dot = 262144.000000  (expected 262144)
[e7470 sdk] constants ok   sustained=2600MHz, BW=24.0GB/s, L1tile=4096 floats
[e7470 sdk] SDK v1.0.0 - ALL TESTS PASSED
```

## License

MIT License. See `LICENSE`.
