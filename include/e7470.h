#pragma once
#ifndef E7470_H
#define E7470_H

/* ================================================================
 * e7470.h — Master Include for the E7470 Hardware-Aware SDK
 * Dell Latitude E7470 / Intel Core i5-6300U (Skylake-U)
 *
 * Every AI-generated source file for this machine starts with ONE line:
 *   #include "e7470.h"
 *
 * In C++ files that use the iGPU / SYCL scheduler, ALSO include:
 *   #include "e7470_sycl.hpp"
 * (e7470_sycl.hpp is NOT auto-included here because it requires
 *  the DPC++ compiler — CPU-only C files should not need it.)
 *
 * What this include provides:
 *   e7470_power.h   → thermal/power/bandwidth constants (Rules 2, 21-23)
 *   e7470_alloc.h   → arena allocator, no malloc (Rules 1, 3)
 *   e7470_simd.h    → AVX2 FMA patterns, 8-acc reduction, tiling,
 *                      prefetch distances, store policy (Rules 4-9, 17)
 *   e7470_thread.h  → HT sibling pinning, OMP discipline (Rules 19, 20)
 *
 * ================================================================
 * CONDITIONAL RULES — Check before writing code with these features:
 *
 * Rule 24 — H.264 / HEVC video decode:
 *   Route through Intel oneVPL hardware decode → NV12 output buffer.
 *   Do NOT write a software decode path.
 *
 * Rule 25 — Video/image scaling or YUV↔RGB conversion:
 *   Use D3D11 Video Processor / DXVA2.
 *   Do NOT write a SYCL/OpenCL kernel for standard scaling.
 *
 * Rule 26 — GUI / render loop:
 *   Block the main UI thread on GetMessage() (0% idle CPU).
 *   Run the render pipeline on a SEPARATE dedicated thread.
 *   Pace the render thread to VBlank via DXGI Present sync intervals.
 *   Do NOT use a spin-lock pacing loop.
 * ================================================================
 *
 * NO MKL DEPENDENCY. This SDK implements all compute patterns from
 * scratch using AVX2 intrinsics tuned to Skylake-U micro-architecture.
 * Intel dropped Skylake-U optimisation in MKL 2023+. Our hand-coded
 * paths outperform MKL's generic fallback on this chip.
 * ================================================================ */

#include "e7470_power.h"
#include "e7470_alloc.h"
#include "e7470_simd.h"
#include "e7470_thread.h"

/* SDK version */
#define E7470_SDK_VERSION_MAJOR  1
#define E7470_SDK_VERSION_MINOR  0
#define E7470_SDK_VERSION_PATCH  0
#define E7470_SDK_VERSION_STR    "1.0.0"

#endif /* E7470_H */
