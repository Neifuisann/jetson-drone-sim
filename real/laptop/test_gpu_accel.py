#!/usr/bin/env python3
"""Unit, numerical parity, Python 3.6 AST, CUDA syntax, and microbenchmark tests for real/jetson/gpu/.

Verifies:
  1. Strict Python 3.6 AST compatibility (no :=, no f'{x=}', no match, no pymavlink) across all
     files under real/jetson/gpu/ and modified fast-path hooks.
  2. Clean build/load of libdrone_gpu_cpu.so and exact C ABI introspection.
  3. Host-side g++ -std=c++14 -Wall -Wextra -fsyntax-only validation of all 4 Maxwell sm_53 .cu files
     (catching typos/signature mismatches even on machines without nvcc).
  4. Numerical parity between libdrone_gpu_cpu.so and Python/NumPy/OpenCV references across:
     - Kernel A: IR ROI stats, Zhang Sobel gradient, 4x5 visual texture richness, LUT+CLAHE,
                 stereo pair processing, glare soft-clamp, adaptive CLAHE, saturated-depth mask.
     - Kernel B: Dense CSM search grid (f32 + u8 LUT, aligned + non-aligned steps, top-K NMS),
                 CsmMapHandle BnB pyramid node scoring (levels 0..5), and full 360-deg BnB search
                 matching real/loopclose/scan_loc.py.
     - Kernel C: D430 3D levelled depth obstacles (0 cm exact parity vs depth_obstacle.Obstacles),
                 flying-pixel & IR-saturation outlier filter, and levelled body-FLU Virtual 2D LiDAR
                 slice geometry & sign conventions (REP-103 CCW, cam_dx offset).
     - Kernel D: Belly optical flow _local_min_eig (blur3=False/True), _patch_ncc, specular_mask,
                 and VPI 1.2 wrapper graceful OpenCV fallback.
  5. Real data parity & microbenchmarks on data_bench/depth_cap/depth_cap_desk.npz and
     data_bench/auto_map_20261216_085451.npz (skipped cleanly if data_bench is absent).
"""
import ast
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETSON_DIR = os.path.join(REPO, "real", "jetson")
GPU_DIR = os.path.join(JETSON_DIR, "gpu")
LOOPCLOSE_DIR = os.path.join(REPO, "real", "loopclose")
DATA_BENCH = os.path.join(REPO, "data_bench")

for _p in (JETSON_DIR, LOOPCLOSE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu import accel as acc  # noqa: E402
from gpu import vpi_backend  # noqa: E402
import rs_ir_pub  # noqa: E402
import depth_obstacle  # noqa: E402
import belly_flow  # noqa: E402
import scan_loc  # noqa: E402


class TestGpuBuildAndCompatibility(unittest.TestCase):
    def test_python36_ast_compatibility(self):
        """All real/jetson/gpu/*.py and hooked real/jetson/*.py must parse as strict Python 3.6."""
        py_files = [
            os.path.join(GPU_DIR, "__init__.py"),
            os.path.join(GPU_DIR, "accel.py"),
            os.path.join(GPU_DIR, "vpi_backend.py"),
            os.path.join(JETSON_DIR, "rs_ir_pub.py"),
            os.path.join(JETSON_DIR, "depth_obstacle.py"),
            os.path.join(JETSON_DIR, "belly_flow.py"),
        ]
        for path in py_files:
            with open(path, "r") as f:
                src = f.read()
            tree = ast.parse(src, filename=path, feature_version=(3, 6))
            for node in ast.walk(tree):
                self.assertNotEqual(type(node).__name__, "NamedExpr", "walrus := in %s" % path)
                self.assertNotEqual(type(node).__name__, "Match", "match in %s" % path)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("pymavlink"), "pymavlink in %s" % path)
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertFalse(mod.startswith("pymavlink"), "pymavlink in %s" % path)
                    self.assertFalse(mod == "__future__" and any(a.name == "annotations" for a in node.names),
                                     "future annotations (3.7+) in %s" % path)

    def test_cpp_shared_lib_loaded_and_abi(self):
        """libdrone_gpu_cpu.so must be built, load cleanly, and report ABI v1."""
        so_path = os.path.join(GPU_DIR, "libdrone_gpu_cpu.so")
        self.assertTrue(os.path.isfile(so_path), "missing %s (run make -C real/jetson/gpu cpu)" % so_path)
        info = acc.backend_info(backend="cpp")
        self.assertEqual(info["backend"], "cpp_cpu")
        self.assertEqual(info["abi_version"], 1)
        self.assertGreater(info["capabilities"] & 1, 0)
        self.assertEqual(acc.get_backend(backend="numpy"), "numpy")
        self.assertEqual(acc.gpu_shutdown(backend="cpp"), 0)

    def test_cuda_sources_syntax_and_abi_coverage(self):
        """Type-check all 4 Maxwell sm_53 .cu files via strict g++ -std=c++14 -Wall -Wextra -Werror
        and verify all P0/P1/P2 sm_53 hardening invariants + 100% C ABI symbol coverage."""
        if shutil.which("g++") is None:
            self.skipTest("g++ not available")
        cu_files = ["ir_tone_cuda.cu", "csm_cuda.cu", "depth_cuda.cu", "belly_cuda.cu"]
        kernel_e_files = ["icp_cpu.cpp", "gridmap_cpu.cpp"]
        mock_hdr = """
#ifndef CUDA_RUNTIME_H
#define CUDA_RUNTIME_H
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <algorithm>
typedef int cudaError_t;
typedef void* cudaStream_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
enum { cudaHostAllocDefault = 0, cudaHostAllocMapped = 2, cudaDeviceMapHost = 8, cudaDeviceScheduleBlockingSync = 4, cudaStreamNonBlocking = 1 };
struct uint3 { unsigned int x, y, z; };
struct dim3 { unsigned int x, y, z; dim3(unsigned int a=1,unsigned int b=1,unsigned int c=1):x(a),y(b),z(c){} };
struct cudaDeviceProp { char name[256]; int major, minor, multiProcessorCount; size_t totalGlobalMem; };
static const uint3 threadIdx = {0,0,0}, blockIdx = {0,0,0};
static const dim3 blockDim(1,1,1), gridDim(1,1,1);
#define __global__
#define __device__
#define __host__
#define __shared__
#define __constant__
#define __restrict__
inline void __syncthreads() {}
template <typename T> inline T __ldg(const T* p) { return *p; }
inline int __float2int_rn(float f) { return static_cast<int>(std::rint(f)); }
template <typename T> inline T atomicAdd(T* p, T v) { T o = *p; *p += v; return o; }
template <typename T> inline T atomicMin(T* p, T v) { T o = *p; if (v < *p) *p = v; return o; }
template <typename T> inline T atomicMax(T* p, T v) { T o = *p; if (v > *p) *p = v; return o; }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
inline unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
inline cudaError_t cudaMalloc(void**, size_t) { return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaHostAlloc(void**, size_t, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaFreeHost(void*) { return cudaSuccess; }
inline cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceFlags(unsigned int*) { return cudaSuccess; }
inline cudaError_t cudaSetDeviceFlags(unsigned int) { return cudaSuccess; }
inline cudaError_t cudaGetLastError(void) { return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError(void) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int*) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int) { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
template <typename T> inline cudaError_t cudaMemcpyToSymbolAsync(const T&, const void*, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline void _drone_check_launch(dim3, dim3, size_t = 0, cudaStream_t = nullptr) {}
#endif
"""
        all_cuda_lib_src = ""
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "cuda_runtime.h"), "w") as f:
                f.write(mock_hdr)
            for cu in cu_files:
                src_p = os.path.join(GPU_DIR, "src", cu)
                with open(src_p, "r") as f:
                    src = f.read()
                all_cuda_lib_src += "\n" + src
                cleaned = re.sub(r"(\w+)\s*<<<([^>]+)>>>\s*\(", r"_drone_check_launch(\2); \1(", src)
                tmp_cpp = os.path.join(td, cu + ".cpp")
                with open(tmp_cpp, "w") as f:
                    f.write(cleaned)
                p = subprocess.run(
                    ["g++", "-std=c++14", "-Wall", "-Wextra", "-Werror",
                     "-x", "c++", "-fsyntax-only", "-I" + td,
                     "-I" + os.path.join(GPU_DIR, "include"),
                     "-I" + os.path.join(GPU_DIR, "src"), tmp_cpp],
                    capture_output=True, text=True,
                )
                self.assertEqual(p.returncode, 0, "Syntax/warning failure in %s:\n%s" % (cu, p.stderr))
                # Ensure host extern "C" section never uses unqualified min()/max() (CUDA device-only builtins)
                host_part = src.split('extern "C"', 1)[1] if 'extern "C"' in src else ""
                bad_mm = re.findall(r"(?<!std::)\b(?:min|max)\s*\(", host_part)
                self.assertEqual(bad_mm, [], "Unqualified host min/max in %s: %r" % (cu, bad_mm))
                # P1: every kernel launch must be checked with DRONE_CUDA_CHECK_LAUNCH()
                src_lines = src.splitlines()
                for li, line in enumerate(src_lines):
                    if "<<<" in line:
                        win = "\n".join(src_lines[li:li + 18])
                        self.assertIn("DRONE_CUDA_CHECK_LAUNCH();", win,
                                      "Missing DRONE_CUDA_CHECK_LAUNCH() after %s:%d" % (cu, li + 1))
                # P1: no function-local static Workspace (avoids __cxa_finalize crash after libcudart unload)
                self.assertIsNone(re.search(r"static\s+\w*Workspace\s+\w+\s*;", src),
                                  "Function-local static Workspace destructor in %s" % cu)
                # P1: no uncached mapped-host atomics on sm_53
                self.assertIsNone(re.search(r"(glare_stats|fly_cnt|counters)\.d_ptr", src),
                                  "Uncached mapped-host atomic pointer in %s" % cu)
                # P0/P1: no early return before __syncthreads() in any __global__ kernel
                for km in re.finditer(r"__global__\s+void\s+(\w+)\s*\([^)]*\)\s*\{", src):
                    i = km.end()
                    depth = 1
                    while i < len(src) and depth > 0:
                        if src[i] == "{":
                            depth += 1
                        elif src[i] == "}":
                            depth -= 1
                        i += 1
                    body = src[km.end():i - 1]
                    if "__syncthreads()" in body:
                        before_sync = body[:body.rfind("__syncthreads()")]
                        self.assertNotIn("return", before_sync,
                                         "Early return before __syncthreads() in %s (%s)" % (km.group(1), cu))

            # P0 WAR barrier check in k_clahe_tile_hist_cdf
            ir_src = open(os.path.join(GPU_DIR, "src", "ir_tone_cuda.cu"), "r").read()
            m_war = re.search(r"total_clipped\s*=\s*s_scan\[0\];(.*?)s_scan\[tid\]\s*=\s*h_val;", ir_src, re.S)
            self.assertIsNotNone(m_war)
            self.assertIn("__syncthreads();", m_war.group(1), "Missing P0 WAR __syncthreads() in k_clahe_tile_hist_cdf")
            # MF-3 / NTH-2: ir_tone_cuda.cu synchronizes stream on error paths & guards src==dst aliasing
            self.assertIn("StreamErrorSyncGuard", ir_src)
            self.assertIn("ptrs_overlap_u8", ir_src)

            # MF-3 / MF-4: csm_cuda.cu lazy pts_uploaded, stream sync before delete m, finiteness & int32 OOB guard
            csm_src = open(os.path.join(GPU_DIR, "src", "csm_cuda.cu"), "r").read()
            self.assertIn("bool& pts_uploaded", csm_src)
            self.assertNotIn("__shared__ int16_t s_ix", csm_src)
            self.assertIn("__shared__ int32_t s_ix", csm_src)
            self.assertIn("kOobCoord", csm_src)
            # In drone_csm_bnb_search, must NOT issue upfront async H2D of ws.ix_pts before pyramid loop
            bnb_sec = csm_src.split("int drone_csm_bnb_search(", 1)[1]
            self.assertNotIn("cudaMemcpyAsync(ws.ix_pts.ptr", bnb_sec)
            # Every `delete m;` in drone_csm_map_create must be immediately preceded by cudaStreamSynchronize(stream)
            map_sec = csm_src.split("DroneCsmMap* drone_csm_map_create(", 1)[1].split("void drone_csm_map_destroy", 1)[0]
            map_lines = map_sec.splitlines()
            for li, line in enumerate(map_lines):
                if "delete m;" in line:
                    prev_win = "\n".join(map_lines[max(0, li - 3):li])
                    self.assertIn("cudaStreamSynchronize(stream)", prev_win,
                                  "Missing cudaStreamSynchronize(stream) before delete m in drone_csm_map_create")

            # NTH-1: belly_cuda.cu guards pts_xy/p0_xy/p1_xy finiteness on both host and device
            belly_src = open(os.path.join(GPU_DIR, "src", "belly_cuda.cu"), "r").read()
            self.assertIn("d_isfinite(px)", belly_src)
            self.assertIn("d_isfinite(fx0)", belly_src)

            # P2 ARM64 Cortex-A57 flags present for nvcc in Makefile & CMakeLists.txt
            mk_src = open(os.path.join(GPU_DIR, "Makefile"), "r").read()
            cm_src = open(os.path.join(GPU_DIR, "CMakeLists.txt"), "r").read()
            self.assertIn("-mcpu=cortex-a57", mk_src)
            self.assertIn("-mcpu=cortex-a57", cm_src)

        for ke in kernel_e_files:
            with open(os.path.join(GPU_DIR, "src", ke), "r") as f:
                all_cuda_lib_src += "\n" + f.read()

        # Verify every public C ABI function in drone_gpu_api.h is implemented in the CUDA library sources
        with open(os.path.join(GPU_DIR, "include", "drone_gpu_api.h"), "r") as f:
            hdr = f.read()
        expected_syms = set(re.findall(r"\b(drone_[a-z0-9_]+)\s*\(", hdr))
        for sym in sorted(expected_syms):
            self.assertIn(sym + "(", all_cuda_lib_src, "CUDA backend missing C ABI symbol %s" % sym)


class TestKernelAIrToneAndTexture(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        y, x = np.mgrid[0:480, 0:640]
        base = 65.0 + 35.0 * np.sin(x * 0.08) * np.cos(y * 0.06) + rng.normal(0, 8.0, (480, 640))
        self.rich_img = np.clip(base, 18, 220).astype(np.uint8)
        self.blank_img = np.clip(80.0 + rng.normal(0, 1.0, (480, 640)), 70, 90).astype(np.uint8)
        self.roi = rs_ir_pub.parse_roi("0.10,0.25,0.90,0.875", 640, 480)
        tm = rs_ir_pub.ToneMapper(clahe_clip=1.2, glare_thr=248.0)
        self.lut = tm.lut(85.0, 12000.0, 160.0)

    def test_roi_metrics_and_gradient_parity(self):
        p50_ref, sat_ref, mean_ref = rs_ir_pub.roi_stats(self.rich_img, self.roi)
        grad_ref = rs_ir_pub.roi_gradient_score(self.rich_img, self.roi)
        m_cpp = acc.ir_roi_metrics(self.rich_img, self.roi, compute_grad=True, compute_texture=True, backend="cpp")
        m_np = acc.ir_roi_metrics(self.rich_img, self.roi, compute_grad=True, compute_texture=True, backend="numpy")
        self.assertAlmostEqual(m_cpp["p50_roi"], p50_ref, places=5)
        self.assertAlmostEqual(m_cpp["sat_frac_roi"], sat_ref, places=6)
        self.assertAlmostEqual(m_cpp["mean_full"], mean_ref, places=4)
        self.assertAlmostEqual(m_cpp["grad_score"], grad_ref, places=3)
        self.assertAlmostEqual(m_np["p50_roi"], p50_ref, places=5)
        self.assertAlmostEqual(m_cpp["texture_score"], m_np["texture_score"], delta=2.0)
        self.assertAlmostEqual(m_cpp["left_richness"], m_np["left_richness"], delta=2.0)
        self.assertAlmostEqual(m_cpp["right_richness"], m_np["right_richness"], delta=2.0)

    def test_visual_texture_richness_discriminates_blank_wall_and_sides(self):
        m_rich = rs_ir_pub.roi_texture_metrics(self.rich_img, self.roi)
        m_blank = rs_ir_pub.roi_texture_metrics(self.blank_img, self.roi)
        self.assertGreater(m_rich["texture_score"], 30.0)
        self.assertLess(m_blank["texture_score"], 8.0)
        self.assertGreater(m_rich["fast_corner_est"], 100)
        self.assertEqual(len(m_rich["grid_richness"]), 20)

        # Left-half textured, right-half blank -> left_richness >> right_richness
        split = self.blank_img.copy()
        split[:, :260] = self.rich_img[:, :260]
        m_sp = rs_ir_pub.roi_texture_metrics(split, self.roi)
        self.assertGreater(m_sp["left_richness"], m_sp["right_richness"] + 25.0)

    def test_fused_lut_clahe_parity_and_adaptive_clip(self):
        ref_cv = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8)).apply(cv2.LUT(self.rich_img, self.lut))
        out_cpp, gcnt, _ = acc.ir_lut_clahe(self.rich_img, self.lut, clahe_clip=1.2, backend="cpp")
        diff = np.abs(ref_cv.astype(np.int32) - out_cpp.astype(np.int32))
        self.assertLessEqual(int(diff.max()), 1)
        self.assertGreater(float(np.mean(diff == 0)), 0.97)
        self.assertEqual(gcnt, 0)

        # LUT-only mode (clahe_clip = 0.0) must be bit-exact
        out_lut, _, _ = acc.ir_lut_clahe(self.rich_img, self.lut, clahe_clip=0.0, backend="cpp")
        self.assertTrue(np.array_equal(out_lut, cv2.LUT(self.rich_img, self.lut)))

        # Adaptive CLAHE boosts low-texture scenes without boosting rich scenes — on BOTH auto (CPU/OpenCV) & force (C++/CUDA)
        for mode in ("auto", "force"):
            tm_base = rs_ir_pub.ToneMapper(clahe_clip=1.2, adaptive_clahe=False, use_gpu_accel=mode)
            tm_ad = rs_ir_pub.ToneMapper(clahe_clip=1.2, adaptive_clahe=True, clahe_max=2.4, use_gpu_accel=mode)
            self.assertAlmostEqual(tm_ad.effective_clahe_clip(45.0), 1.2, places=5)
            self.assertGreater(tm_ad.effective_clahe_clip(5.0), 2.0)
            self.assertLessEqual(tm_ad.effective_clahe_clip(0.0), 2.4)
            # Low-texture image with mild contrast must visibly change under adaptive_clahe
            low_tex = self.blank_img.copy()
            low_tex[200:280, 260:380] = np.clip(low_tex[200:280, 260:380].astype(np.int32) + 8, 0, 255).astype(np.uint8)
            b1, _ = tm_base.process_pair(low_tex, low_tex, self.lut, roi=self.roi)
            a1, a2 = tm_ad.process_pair(low_tex, low_tex, self.lut, roi=self.roi, compute_texture=True)
            self.assertEqual(a1.shape, low_tex.shape)
            self.assertEqual(a2.shape, low_tex.shape)
            self.assertIsNotNone(tm_ad.last_texture)
            self.assertGreater(int(np.abs(a1.astype(int) - b1.astype(int)).max()), 0,
                               "adaptive_clahe had no effect in mode=%s" % mode)
            # Single-frame process() must also honor adaptive_clahe
            a_single = tm_ad.process(low_tex, self.lut)
            b_single = tm_base.process(low_tex, self.lut)
            self.assertGreater(int(np.abs(a_single.astype(int) - b_single.astype(int)).max()), 0,
                               "adaptive_clahe process() had no effect in mode=%s" % mode)
            # Rich image (>= 28 texture) keeps clip unchanged -> identical output
            r_base = tm_base.process(self.rich_img, self.lut)
            r_ad = tm_ad.process(self.rich_img, self.lut)
            self.assertTrue(np.array_equal(r_base, r_ad))

    def test_glare_soft_clamp_and_mask_saturated_depth(self):
        glare_img = self.rich_img.copy()
        glare_img[100:130, 260:320] = 253  # compact specular glare (~0.6% < 5%)
        o1, o2, met = acc.ir_process_pair(
            glare_img, glare_img, self.lut, clahe_clip=1.2, glare_thr=248,
            apply_glare_clamp=True, compute_texture=True, backend="cpp",
        )
        self.assertTrue(met["glare_applied"])
        self.assertEqual(met["glare_pixels"], 30 * 60)
        # Compact glare peak should be damped well below saturated 255
        self.assertLess(float(o1[110:120, 280:300].mean()), 220.0)
        self.assertTrue(np.array_equal(o1, o2))

        # Saturated depth mask zeroes glare box + rim
        depth = np.full((480, 640), 2000, dtype=np.uint16)
        d_out, frac = acc.mask_saturated_depth(depth, glare_img, thr=250, grow_px=8.0, backend="cpp")
        self.assertGreater(frac, 0.005)
        self.assertEqual(int(d_out[115, 290]), 0)
        self.assertEqual(int(d_out[10, 10]), 2000)


class TestKernelBCsmAndBnB(unittest.TestCase):
    def setUp(self):
        # Synthetic L-shaped room map (12m x 12m, 5 cm res)
        pts = []
        for s in np.linspace(-5.0, 5.0, 200):
            pts.append((s, -4.0))
            pts.append((s, 4.0))
            pts.append((-5.0, s))
            pts.append((5.0, s))
        # Interior pillar for yaw disambiguation
        for s in np.linspace(-1.0, 1.5, 50):
            pts.append((1.5, s))
        pts = np.asarray(pts, dtype=np.float64)
        pts_dup = np.vstack([pts, pts])  # >= min_hits=2
        self.gm = scan_loc.GridMap.build(pts_dup, res=0.05, min_hits=2, pad=2.0)
        self.lut_f32 = scan_loc._dist_exp_lut(self.gm, 0.15)
        self.lut_u8 = np.clip(np.rint(self.lut_f32 * 255.0), 0, 255).astype(np.uint8)
        # Scan from pose (0.5, -0.3, 0.4 rad)
        self.true_pose = np.array([0.5, -0.3, 0.4], dtype=np.float64)
        c, s = math.cos(-self.true_pose[2]), math.sin(-self.true_pose[2])
        R = np.array([[c, -s], [s, c]])
        sub_pts = pts[::5]
        self.scan_xy = ((sub_pts - self.true_pose[:2]) @ R.T).astype(np.float32)

    def test_csm_search_grid_exact_parity_with_scan_loc(self):
        xs = np.arange(-0.6, 0.61, self.gm.res, dtype=np.float32)
        ys = np.arange(-0.6, 0.61, self.gm.res, dtype=np.float32)
        yaws = np.radians(np.arange(-12.0, 12.1, 3.0)).astype(np.float32)
        center = (0.35, -0.15, 0.35)

        vol_ref, _, _, _ = scan_loc._search_vol(self.gm, self.scan_xy, center, xs, ys, yaws, sigma=0.15)
        vol_cpp, tk_cpp = acc.csm_search_grid(
            self.lut_f32, self.gm.origin, self.gm.res, self.scan_xy, center, xs, ys, yaws,
            topk=3, backend="cpp",
        )
        vol_np, tk_np = acc.csm_search_grid(
            self.lut_f32, self.gm.origin, self.gm.res, self.scan_xy, center, xs, ys, yaws,
            topk=3, backend="numpy",
        )
        self.assertEqual(vol_cpp.shape, vol_ref.shape)
        self.assertLess(float(np.abs(vol_ref - vol_cpp).max()), 1e-4)
        self.assertLess(float(np.abs(vol_ref - vol_np).max()), 5e-4)
        self.assertGreaterEqual(len(tk_cpp), 1)
        # Top pose should localize close to true_pose
        _, bx, by, byaw = tk_cpp[0]
        self.assertLess(math.hypot(bx - self.true_pose[0], by - self.true_pose[1]), 0.12)
        self.assertLess(abs(scan_loc.wrap(byaw - self.true_pose[2])), math.radians(5.0))

        # Non-integer cell step fallback parity
        xs_frac = np.linspace(-0.4, 0.4, 11, dtype=np.float32)
        ys_frac = np.linspace(-0.4, 0.4, 11, dtype=np.float32)
        vol_f_ref, _, _, _ = scan_loc._search_vol(self.gm, self.scan_xy, center, xs_frac, ys_frac, yaws[:3], sigma=0.15)
        vol_f_cpp, _ = acc.csm_search_grid(
            self.lut_f32, self.gm.origin, self.gm.res, self.scan_xy, center, xs_frac, ys_frac, yaws[:3], backend="cpp",
        )
        self.assertLess(float(np.abs(vol_f_ref - vol_f_cpp).max()), 1e-4)

    def test_bnb_node_scoring_f32_and_u8_parity(self):
        pyr_ref = scan_loc.bnb_pyramid(self.gm, sigma=0.20, max_depth=5)
        lut20 = scan_loc._dist_exp_lut(self.gm, 0.20)
        mh_f32 = acc.CsmMapHandle(lut20, self.gm.origin, self.gm.res, max_depth=5, backend="cpp")
        mh_u8 = acc.CsmMapHandle(np.clip(np.rint(lut20 * 255.0), 0, 255).astype(np.uint8),
                                 self.gm.origin, self.gm.res, max_depth=5, backend="cpp")
        mh_u8_np = acc.CsmMapHandle(np.clip(np.rint(lut20 * 255.0), 0, 255).astype(np.uint8),
                                    self.gm.origin, self.gm.res, max_depth=5, backend="numpy")
        try:
            angs = np.linspace(-math.pi, math.pi, 36, endpoint=False)
            ix_p, iy_p = scan_loc._bnb_precompute_scans(pyr_ref, self.scan_xy, angs)
            ia = np.arange(36, dtype=np.int32).repeat(8)
            bx = np.full(len(ia), mh_f32.pad + mh_f32.nx // 2, dtype=np.int32)
            by = np.full(len(ia), mh_f32.pad + mh_f32.ny // 2, dtype=np.int32)
            for h in range(6):
                s_ref = scan_loc._bnb_score_nodes(pyr_ref, h, ix_p, iy_p, ia, bx, by)
                s_cpp = acc.csm_bnb_score_nodes(mh_f32, h, ix_p, iy_p, ia, bx, by)
                self.assertEqual(s_cpp.dtype, np.float32)
                self.assertLess(float(np.abs(s_ref - s_cpp).max()), 1e-4)

                u_cpp = acc.csm_bnb_score_nodes(mh_u8, h, ix_p, iy_p, ia, bx, by)
                u_np = acc.csm_bnb_score_nodes(mh_u8_np, h, ix_p, iy_p, ia, bx, by)
                self.assertEqual(u_cpp.dtype, np.int64)
                self.assertTrue(np.array_equal(u_cpp, u_np))

            # Full 360-deg kidnapped-robot global relocalization: verify cpp vs numpy parity & topk_poses
            mh_f32_np = acc.CsmMapHandle(lut20, self.gm.origin, self.gm.res, max_depth=5, backend="numpy")
            try:
                res_cpp = acc.csm_bnb_search(mh_f32, self.scan_xy, (0.0, 0.0, -1.8), xy=2.0, yaw_deg=180.0, h_leaf=1, return_topk=3)
                res_np = acc.csm_bnb_search(mh_f32_np, self.scan_xy, (0.0, 0.0, -1.8), xy=2.0, yaw_deg=180.0, h_leaf=1, return_topk=3)
                self.assertTrue(res_cpp["matched"])
                self.assertTrue(res_np["matched"])
                self.assertIn("topk_poses", res_cpp)
                self.assertIn("topk_poses", res_np)
                self.assertGreaterEqual(len(res_cpp["topk_poses"]), 1)
                self.assertGreaterEqual(len(res_np["topk_poses"]), 1)
                self.assertAlmostEqual(res_cpp["score"], res_np["score"], delta=1e-4)
                self.assertLess(math.hypot(res_cpp["pose"][0] - self.true_pose[0],
                                           res_cpp["pose"][1] - self.true_pose[1]), 0.15)
                self.assertLess(abs(scan_loc.wrap(res_cpp["pose"][2] - self.true_pose[2])), math.radians(5.0))
                self.assertLess(math.hypot(res_np["pose"][0] - res_cpp["pose"][0],
                                           res_np["pose"][1] - res_cpp["pose"][1]), 0.15)
            finally:
                mh_f32_np.close()
        finally:
            mh_f32.close()
            mh_u8.close()
            mh_u8_np.close()


class TestKernelCDepthAndVirtualLidar(unittest.TestCase):
    def test_depth_obstacles_exact_0cm_parity_and_flying_pixel_filter(self):
        rng = np.random.RandomState(7)
        depth = np.full((480, 640), 3200, dtype=np.uint16)
        depth[:, :200] = 1800
        depth[380:, :] = 900  # floor
        depth[0:40, :] = 0    # missing holes
        # Add realistic noise
        mask_nz = depth > 0
        depth[mask_nz] = np.clip(depth[mask_nz].astype(np.int32) + rng.randint(-15, 16, depth.shape)[mask_nz], 1, 65534).astype(np.uint16)

        for mp, roll, pitch, hagl in ((0.0, 0.0, 0.0, 1.0), (8.6, 0.08, -0.06, 1.3), (12.0, -0.1, 0.09, 0.8)):
            ob_py = depth_obstacle.Obstacles(mount_pitch_deg=mp, cam_dz=0.06, cam_dx=0.12, use_accel=False)
            ob_cpp = depth_obstacle.Obstacles(mount_pitch_deg=mp, cam_dz=0.06, cam_dx=0.12, use_accel=True)
            d_py = ob_py.distances(depth, roll=roll, pitch=pitch, hagl=hagl)
            d_cpp = ob_cpp.distances(depth, roll=roll, pitch=pitch, hagl=hagl)
            self.assertTrue(np.array_equal(d_py, d_cpp),
                            "max diff=%d cm for mp=%s r=%s p=%s" % (int(np.abs(d_py.astype(int) - d_cpp.astype(int)).max()), mp, roll, pitch))

        # Flying-pixel & IR-saturation outlier rejection test
        wall = np.full((480, 640), 4000, dtype=np.uint16)
        # Inject 15 isolated flying-pixel speckles at 600 mm into the central azimuth bin (col 316, rows spaced >= 12 px)
        for k in range(15):
            r_i = 120 + k * 12
            wall[r_i, 316] = 600
        d_raw, _ = acc.depth_obstacles(wall, hagl=1.2, kth=10, min_pts=12, fly_min_nbrs=0, backend="cpp")
        d_flt, n_fly = acc.depth_obstacles(wall, hagl=1.2, kth=10, min_pts=12,
                                           fly_grad_mm=250, fly_rel_frac=0.12, fly_min_nbrs=2, backend="cpp")
        self.assertGreaterEqual(n_fly, 15)
        # Without filter, speckles pull central bin to ~60 cm; with filter, central bin reads true 400 cm wall!
        c_bin = 19
        self.assertLess(int(d_raw[c_bin]), 100)
        self.assertGreaterEqual(int(d_flt[c_bin]), 390)

        # IR-saturation sunlit doorway masking inside fused depth kernel
        ir = np.full((480, 640), 90, dtype=np.uint8)
        ir[:, 280:360] = 254  # blown-out sunlit doorway strip
        wall_door = np.full((480, 640), 4000, dtype=np.uint16)
        wall_door[:, 280:360] = 1100  # phantom near depth in saturated strip
        d_sat, n_sat = acc.depth_obstacles(wall_door, hagl=1.2, ir_u8=ir, ir_sat_thr=250, backend="cpp")
        self.assertGreater(n_sat, 0)
        self.assertEqual(int(d_sat[c_bin]), depth_obstacle.UNKNOWN)

    def test_virtual_lidar_flu_geometry_and_sign_convention(self):
        """Left-side nearer wall must map to +y_flu (+angle CCW), cam_dx shifts +x_flu."""
        depth = np.full((480, 640), 3000, dtype=np.uint16)  # 3.0 m flat wall perpendicular to camera
        depth[:, :240] = 2000  # left side of image is 2.0 m wall
        vxy_c, vr_c, va_c = acc.depth_virtual_lidar(
            depth, roll=0.0, pitch=0.0, hagl=1.2, mount_pitch_deg=0.0,
            cam_dx=0.15, cam_dz=0.0, lidar_z=0.0, z_band=(-0.4, 0.4),
            n_rays=79, min_pts=8, step=4, fly_min_nbrs=2, backend="cpp",
        )
        vxy_n, vr_n, va_n = acc.depth_virtual_lidar(
            depth, roll=0.0, pitch=0.0, hagl=1.2, mount_pitch_deg=0.0,
            cam_dx=0.15, cam_dz=0.0, lidar_z=0.0, z_band=(-0.4, 0.4),
            n_rays=79, min_pts=8, step=4, fly_min_nbrs=2, backend="numpy",
        )
        self.assertGreater(len(vr_c), 50)
        self.assertEqual(len(vr_c), len(vr_n))
        self.assertLess(float(np.abs(vr_c - vr_n).max()), 1e-5)
        self.assertLess(float(np.abs(vxy_c - vxy_n).max()), 1e-5)
        # Forward center ray (angle ~ 0): x_flu should be ~3.0 + cam_dx(0.15) = 3.15 m
        mid = int(np.argmin(np.abs(va_c)))
        self.assertAlmostEqual(float(vxy_c[mid, 0]), 3.15, delta=0.04)
        # Left side (va > +0.35 rad) must have +y_flu > 0 and x_flu ~ 2.0 + 0.15 = 2.15 m
        left_m = va_c > 0.35
        self.assertTrue(np.any(left_m))
        self.assertTrue(np.all(vxy_c[left_m, 1] > 0.5))
        self.assertAlmostEqual(float(np.median(vxy_c[left_m, 0])), 2.15, delta=0.06)
        # Right side (va < -0.25 rad) must have y_flu < 0 and x_flu ~ 3.15 m
        right_m = va_c < -0.25
        self.assertTrue(np.any(right_m))
        self.assertTrue(np.all(vxy_c[right_m, 1] < -0.5))
        self.assertAlmostEqual(float(np.median(vxy_c[right_m, 0])), 3.15, delta=0.06)

        # Also verify Obstacles.virtual_lidar wrapper method
        ob = depth_obstacle.Obstacles(mount_pitch_deg=0.0, cam_dx=0.15, cam_dz=0.0)
        wxy, wr, wa = ob.virtual_lidar(depth, hagl=1.2, lidar_z=0.0, z_band=(-0.4, 0.4))
        self.assertEqual(len(wr), len(vr_c))


class TestKernelDBellyAndVpiFallback(unittest.TestCase):
    def test_belly_min_eig_patch_ncc_and_specular_parity(self):
        rng = np.random.RandomState(123)
        g0 = rng.randint(30, 180, size=(360, 640), dtype=np.uint8)
        g1 = np.roll(g0, 3, axis=1)
        pts = np.column_stack([rng.uniform(10, 630, 160), rng.uniform(10, 350, 160)]).astype(np.float32)

        for blur3 in (False, True):
            e_cpp = acc.belly_local_min_eig(g0, pts, blur3=blur3, backend="cpp")
            e_np = acc.belly_local_min_eig(g0, pts, blur3=blur3, backend="numpy")
            self.assertLess(float(np.abs(e_cpp - e_np).max()), 1e-6)

        p1 = pts.copy()
        p1[:, 0] += 3.0
        n_cpp = acc.belly_patch_ncc(g0, g1, pts, p1, half=2, backend="cpp")
        n_np = acc.belly_patch_ncc(g0, g1, pts, p1, half=2, backend="numpy")
        self.assertLess(float(np.abs(n_cpp - n_np).max()), 1e-5)
        # Shifted exact match inside interior must have NCC ~ 1.0
        interior = (pts[:, 0] > 20) & (pts[:, 0] < 610) & (pts[:, 1] > 20) & (pts[:, 1] < 340)
        self.assertGreater(float(np.median(n_cpp[interior])), 0.99)

        # Specular glare mask
        g_gl = g0.copy()
        g_gl[120:160, 220:280] = 245
        bm = belly_flow.mask_img(640, 360)
        m_cpp, gl_cpp, sf_cpp = acc.belly_specular_mask(g_gl, bm, backend="cpp")
        m_np, gl_np, sf_np = acc.belly_specular_mask(g_gl, bm, backend="numpy")
        self.assertIsNotNone(gl_cpp)
        self.assertGreater(sf_cpp, 0.01)
        self.assertGreater(float(np.mean(m_cpp == m_np)), 0.99)

    def test_vpi_backend_probe_and_graceful_opencv_fallback(self):
        probe = vpi_backend.probe_vpi()
        self.assertIn("available", probe)
        self.assertIn("has_vic", probe)
        rng = np.random.RandomState(5)
        g0 = np.clip(100 + 40 * np.sin(np.linspace(0, 40, 640))[None, :] *
                     np.cos(np.linspace(0, 25, 360))[:, None] + rng.normal(0, 5, (360, 640)), 0, 255).astype(np.uint8)
        g1 = np.roll(g0, 2, axis=1)
        pts = np.array([[[200.0, 150.0]], [[320.0, 180.0]], [[420.0, 200.0]]], dtype=np.float32)
        tr = vpi_backend.VpiPyrLKTracker(640, 360, win_size=15, max_level=3, prefer_vpi=True)
        nxt, st, _ = tr.track(g0, g1, pts)
        self.assertEqual(nxt.shape, pts.shape)
        self.assertTrue(np.all(st.ravel() == 1))
        dx_med = float(np.median(nxt[:, 0, 0] - pts[:, 0, 0]))
        self.assertAlmostEqual(dx_med, 2.0, delta=0.35)

        small = vpi_backend.vic_rescale_u8(g0, 160, 90, prefer_vpi=True)
        self.assertEqual(small.shape, (90, 160))
        self.assertEqual(small.dtype, np.uint8)


class TestRealDataParityAndMicrobenchmarks(unittest.TestCase):
    def test_real_depth_and_ir_capture_parity(self):
        p = os.path.join(DATA_BENCH, "depth_cap", "depth_cap_desk.npz")
        if not os.path.isfile(p):
            self.skipTest("missing %s" % p)
        z = np.load(p)
        ir1, ir2, dep = z["ir"][0], z["ir2"][0], z["depth"][0]
        ob_py = depth_obstacle.Obstacles(mount_pitch_deg=8.6, cam_dz=0.06, use_accel=False)
        ob_cpp = depth_obstacle.Obstacles(mount_pitch_deg=8.6, cam_dz=0.06, use_accel=True)
        self.assertTrue(np.array_equal(ob_py.distances(dep, 0.04, -0.03, 1.1),
                                       ob_cpp.distances(dep, 0.04, -0.03, 1.1)))
        tm = rs_ir_pub.ToneMapper(clahe_clip=1.2, glare_thr=0.0)
        lut = tm.lut(100.0, 12000.0, 200.0)
        o1, o2, met = acc.ir_process_pair(ir1, ir2, lut, clahe_clip=1.2, apply_glare_clamp=False,
                                          compute_texture=True, backend="cpp")
        ref1 = tm.process(ir1, lut)
        self.assertLessEqual(int(np.abs(o1.astype(int) - ref1.astype(int)).max()), 1)
        self.assertGreater(met["texture_score"], 10.0)
        # Verify C++ vs NumPy texture_score parity on real desk capture
        roi = rs_ir_pub.parse_roi("0.10,0.25,0.90,0.875", 640, 480)
        m_cpp = acc.ir_roi_metrics(ir1, roi, compute_grad=False, compute_texture=True, backend="cpp")
        m_np = acc.ir_roi_metrics(ir1, roi, compute_grad=False, compute_texture=True, backend="numpy")
        self.assertAlmostEqual(m_cpp["texture_score"], m_np["texture_score"], delta=1.5)

    def test_real_auto_map_csm_and_bnb_speedup(self):
        p = os.path.join(DATA_BENCH, "auto_map_20261216_085451.npz")
        if not os.path.isfile(p):
            self.skipTest("missing %s" % p)
        gm = scan_loc.GridMap.load(p)
        lut = scan_loc._dist_exp_lut(gm, 0.15)
        oy, ox = np.nonzero(gm.occ)
        step = max(1, len(oy) // 80)
        L = np.stack([gm.origin[0] + (ox[::step] + 0.5) * gm.res,
                      gm.origin[1] + (oy[::step] + 0.5) * gm.res], axis=1).astype(np.float32)
        xs = np.arange(-0.8, 0.81, gm.res, dtype=np.float32)
        ys = np.arange(-0.8, 0.81, gm.res, dtype=np.float32)
        yaws = np.radians(np.arange(-9.0, 9.1, 3.0)).astype(np.float32)
        mh_cpp = acc.CsmMapHandle(lut, gm.origin, gm.res, max_depth=5, backend="cpp")
        mh_np = acc.CsmMapHandle(lut, gm.origin, gm.res, max_depth=5, backend="numpy")
        try:
            # Always benchmark C++ directly against explicit pure-NumPy backend (independent of scan_loc hooks)
            t0 = time.perf_counter()
            vol_np, _ = acc.csm_search_grid(lut, gm.origin, gm.res, L, (0.0, 0.0, 0.0), xs, ys, yaws, map_handle=mh_np)
            t_np = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            vol_cpp, _ = acc.csm_search_grid(lut, gm.origin, gm.res, L, (0.0, 0.0, 0.0), xs, ys, yaws, map_handle=mh_cpp)
            t_cpp = (time.perf_counter() - t0) * 1e3
            self.assertLess(float(np.abs(vol_np - vol_cpp).max()), 1e-4)
            self.assertLess(t_cpp, t_np)
        finally:
            mh_cpp.close()
            mh_np.close()

    def test_depth_fly_cnt_exact_parity_and_zero_sat_fast_path(self):
        """P1/P2: depth_obstacles fly_cnt matches == across cpp/numpy; mask_saturated_depth zero-sat is zero-copy."""
        depth = np.full((480, 640), 3200, dtype=np.uint16)
        depth[380:, :] = 700  # floor pixels filtered by height band
        for k in range(15):
            depth[120 + k * 12, 316] = 600   # in-band flying pixels
            depth[400 + (k % 5) * 12, 200 + k * 8] = 1500  # floor-band speckles (excluded by height filter)
        ir = np.full((480, 640), 90, dtype=np.uint8)
        ir[100:260, 240:300] = 254  # in-band IR saturation
        ir[400:460, 240:300] = 254  # floor-band IR saturation
        for ir_thr in (0, 250):
            for fmin in (0, 2):
                d_c, nf_c = acc.depth_obstacles(
                    depth, roll=0.03, pitch=-0.02, hagl=1.1, mount_pitch_deg=8.6, cam_dz=0.06,
                    fly_grad_mm=250, fly_rel_frac=0.12, fly_min_nbrs=fmin,
                    ir_u8=ir, ir_sat_thr=ir_thr, backend="cpp",
                )
                d_n, nf_n = acc.depth_obstacles(
                    depth, roll=0.03, pitch=-0.02, hagl=1.1, mount_pitch_deg=8.6, cam_dz=0.06,
                    fly_grad_mm=250, fly_rel_frac=0.12, fly_min_nbrs=fmin,
                    ir_u8=ir, ir_sat_thr=ir_thr, backend="numpy",
                )
                self.assertTrue(np.array_equal(d_c, d_n))
                self.assertEqual(nf_c, nf_n, "fly_cnt mismatch for ir_thr=%d fmin=%d" % (ir_thr, fmin))

        # Zero-sat fast path returns exact d_in object when out=None and no pixel >= thr
        ir_clean = np.full((480, 640), 80, dtype=np.uint8)
        d_ret, frac = acc.mask_saturated_depth(depth, ir_clean, thr=250, grow_px=8.0, backend="cpp")
        self.assertIs(d_ret, depth)
        self.assertEqual(frac, 0.0)

    def test_vpi_tracker_pyramid_and_image_buffer_cache(self):
        """P2: VpiPyrLKTracker caches prev_pyr & vpi.Image buffers across keyframe and sequential frames."""
        class _Ctx(object):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        class _Arr(object):
            def __init__(self, a):
                self._a = np.asarray(a)
            def cpu(self):
                return self._a

        class _LockBuf(object):
            def __init__(self, buf):
                self._buf = buf
            def __enter__(self):
                return self._buf
            def __exit__(self, *args):
                return False

        stats = {"img_allocs": 0, "pyr_builds": 0}

        class _Img(object):
            def __init__(self, size, fmt):
                stats["img_allocs"] += 1
                self._buf = np.zeros((size[1], size[0]), dtype=np.uint8)
            def lock_cpu(self):
                return _LockBuf(self._buf)
            def gaussian_pyramid(self, levels):
                stats["pyr_builds"] += 1
                return ("pyr", stats["pyr_builds"], levels)

        class _Stream(_Ctx):
            def sync(self):
                pass

        class _MockVpi(object):
            class Backend(object):
                CUDA = _Ctx()
            class Format(object):
                U8 = 1
            Stream = _Stream
            Image = _Img
            @staticmethod
            def asimage(a):
                img = _Img((a.shape[1], a.shape[0]), 1)
                np.copyto(img._buf, a)
                return img
            @staticmethod
            def asarray(a):
                return _Arr(a)
            @staticmethod
            def optflow_pyr_lk(p0, p1, pts0, pts_est, window=15, num_iters=20, epsilon=0.03):
                return _Arr(pts_est._a + 1.5), _Arr(np.zeros(len(pts0._a), dtype=np.uint8))

        old_vpi = vpi_backend._vpi
        try:
            vpi_backend._vpi = _MockVpi
            tr = vpi_backend.VpiPyrLKTracker(64, 48, win_size=15, max_level=3, prefer_vpi=True)
            self.assertTrue(tr.use_vpi)
            g0 = np.full((48, 64), 50, dtype=np.uint8)
            g1 = np.full((48, 64), 70, dtype=np.uint8)
            g2 = np.full((48, 64), 90, dtype=np.uint8)
            pts = np.array([[[20.0, 20.0]], [[30.0, 25.0]]], dtype=np.float32)

            # Frame 1: g0 -> g1 (2 misses, 0 hits)
            nxt, st, _ = tr.track(g0, g1, pts)
            self.assertEqual(stats["pyr_builds"], 2)
            self.assertEqual(stats["img_allocs"], 2)
            self.assertEqual(tr.pyr_cache_hits, 0)
            self.assertTrue(np.all(st.ravel() == 1))

            # Keyframe pattern: g0 -> g2 (g0 hits prev slot -> only 1 new pyr build, 0 new Image allocs!)
            tr.track(g0, g2, pts)
            self.assertEqual(stats["pyr_builds"], 3)
            self.assertEqual(stats["img_allocs"], 2)
            self.assertEqual(tr.pyr_cache_hits, 1)

            # Sequential pattern: g2 -> g1 (g2 hits curr slot -> only 1 new pyr build, 0 new Image allocs!)
            tr.track(g2, g1, pts)
            self.assertEqual(stats["pyr_builds"], 4)
            self.assertEqual(stats["img_allocs"], 2)
            self.assertEqual(tr.pyr_cache_hits, 2)

            # In-place mutation invalidates g1 fingerprint safely (g1 misses -> +1 build, unmutated g2 still hits!)
            g1[0, 0] = 200
            tr.track(g1, g2, pts)
            self.assertEqual(stats["pyr_builds"], 5)
            self.assertEqual(tr.pyr_cache_hits, 3)

            # Mutating g2 as well forces both to rebuild (+2 builds)
            g2[-1, -1] = 123
            tr.track(g2, g1, pts)
            self.assertEqual(stats["pyr_builds"], 6)

            tr.reset()
            self.assertEqual(len(tr._vpi_img_pool), 0)
        finally:
            vpi_backend._vpi = old_vpi


class TestKernelEIcpPolarAndGridMap(unittest.TestCase):
    def setUp(self):
        # Asymmetric L-room with interior partition + diagonal divider (strong rank-3 at both l_char=1.4 and 2.0)
        pts = []
        for s in np.linspace(-5.0, 5.0, 200):
            pts.append((s, -4.0))
            pts.append((s, 4.0))
            pts.append((-5.0, s))
            pts.append((5.0, s))
        for s in np.linspace(-2.5, 2.0, 90):
            pts.append((2.2, s))
        for s in np.linspace(-3.5, 1.5, 100):
            pts.append((s, 1.8))
        pts = np.asarray(pts, dtype=np.float64)
        self.gm = scan_loc.GridMap.build(np.vstack([pts, pts]), res=0.05, min_hits=2, pad=2.0)
        self.true_pose = np.array([0.45, -0.35, 0.32], dtype=np.float64)
        c, s = math.cos(-self.true_pose[2]), math.sin(-self.true_pose[2])
        R = np.array([[c, -s], [s, c]])
        # Physically realistic single-return 2D LiDAR scan (nearest hit per 1.5-deg ray -> zero self-occlusion)
        rel_all = ((pts - self.true_pose[:2]) @ R.T)
        r_all = np.hypot(rel_all[:, 0], rel_all[:, 1])
        a_all = np.arctan2(rel_all[:, 1], rel_all[:, 0])
        bins = np.floor((a_all + math.pi) / (2.0 * math.pi) * 240.0).astype(np.int32) % 240
        vis_pts = []
        for b in range(240):
            idx = np.nonzero(bins == b)[0]
            if idx.size > 0:
                best_i = idx[int(np.argmin(r_all[idx]))]
                vis_pts.append(rel_all[best_i])
        self.scan_xy = (np.asarray(vis_pts, dtype=np.float64) + 1e-4)

        # Pure parallel-wall corridor (rank-2 with well-defined u_perp along y)
        cpts = []
        for s_x in np.linspace(-8.0, 8.0, 320):
            cpts.append((s_x, -1.5))
            cpts.append((s_x, 1.5))
        cpts = np.asarray(cpts, dtype=np.float64)
        self.gm_corr = scan_loc.GridMap.build(np.vstack([cpts, cpts]), res=0.05, min_hits=2, pad=2.0)
        self.scan_corr = cpts[(np.abs(cpts[:, 0]) < 4.0)][::2]

    def test_icp_2d_exact_parity_cauchy_gm_and_corridor_rank2(self):
        prior = self.true_pose + np.array([0.14, -0.11, 0.08])
        for kernel in ("cauchy", "gm"):
            for l_char in (1.4, 2.0):
                for zhang in (True, False):
                    r_py = scan_loc.icp(self.gm, self.scan_xy, prior, kernel=kernel, l_char=l_char, zhang_remap=zhang)
                    r_cpp = acc.csm_icp_2d(self.gm, self.scan_xy, prior, kernel=kernel, l_char=l_char, zhang_remap=zhang, backend="cpp")
                    self.assertIsNotNone(r_py)
                    self.assertIsNotNone(r_cpp)
                    self.assertTrue(r_cpp["ok"])
                    self.assertEqual(r_cpp["rank"], r_py["rank"])
                    self.assertLess(math.hypot(r_cpp["pose"][0] - r_py["pose"][0],
                                               r_cpp["pose"][1] - r_py["pose"][1]), 1e-4)
                    self.assertLess(abs(scan_loc.wrap(r_cpp["pose"][2] - r_py["pose"][2])), 1e-4)
                    self.assertAlmostEqual(r_cpp["inl10"], r_py["inl"], delta=1e-6)
                    self.assertLess(float(np.abs(r_cpp["lam"] - r_py["lam"]).max()), 1e-4)
                    self.assertLess(float(np.abs(r_cpp["cov"] - r_py["cov"]).max()), 1e-4)
                    self.assertGreater(r_cpp["n_d10"], 0)
                    self.assertGreaterEqual(r_cpp["n_d50"], r_cpp["n_d10"])
                    self.assertLess(r_cpp["med_res"], 0.1)
                    self.assertLess(r_cpp["rmse"], 0.1)
                    self.assertGreaterEqual(r_cpp["iters"], 1)

        # Parallel corridor rank-2 + u_perp parity
        pr_c = np.array([0.20, 0.12, 0.03], dtype=np.float64)
        rc_py = scan_loc.icp(self.gm_corr, self.scan_corr, pr_c, kernel="cauchy", l_char=2.0, zhang_remap=True)
        rc_cpp = acc.csm_icp_2d(self.gm_corr, self.scan_corr, pr_c, kernel="cauchy", l_char=2.0, zhang_remap=True, backend="cpp")
        self.assertIsNotNone(rc_py)
        self.assertIsNotNone(rc_cpp)
        self.assertEqual(rc_cpp["rank"], 2)
        self.assertEqual(rc_cpp["rank"], rc_py["rank"])
        self.assertIsNotNone(rc_cpp["u_perp"])
        self.assertLess(float(np.abs(rc_cpp["u_perp"] - rc_py["u_perp"]).max()), 1e-6)
        self.assertLess(math.hypot(rc_cpp["pose"][0] - rc_py["pose"][0],
                                   rc_cpp["pose"][1] - rc_py["pose"][1]), 1e-4)

    def test_scan_polar_metrics_exact_parity(self):
        for pose in (self.true_pose, self.true_pose + np.array([0.3, -0.2, 0.4])):
            mp = scan_loc._scan_polar_metrics(self.gm, self.scan_xy, pose, n_bins=72)
            mc = acc.scan_polar_metrics(self.gm, self.scan_xy, pose, n_bins=72, backend="cpp")
            for k in mp:
                self.assertAlmostEqual(float(mc[k]), float(mp[k]), places=6, msg="polar mismatch on %s" % k)
        # True pose must have high agreement & zero pierce
        mt = acc.scan_polar_metrics(self.gm, self.scan_xy, self.true_pose, n_bins=72, backend="cpp")
        self.assertGreater(mt["chamfer_gm"], 0.85)
        self.assertLess(mt["polar_pierce"], 0.05)

    def test_icp_multihyp_2d_standard_and_coarse_to_fine(self):
        # 7 hypotheses: 1 near true pose (0.55 m offset for coarse-to-fine), 6 distractors
        hyps = np.array([
            self.true_pose + np.array([2.2, 1.8, 1.5]),
            self.true_pose + np.array([-2.0, 1.5, -1.2]),
            self.true_pose + np.array([0.12, -0.10, 0.06]),
            self.true_pose + np.array([0.0, 0.0, math.pi]),
            self.true_pose + np.array([1.5, -1.5, 0.9]),
            self.true_pose + np.array([-1.5, -1.5, -2.0]),
            self.true_pose + np.array([0.55, -0.45, 0.12]),
        ], dtype=np.float64)
        mh_cpp = acc.csm_icp_multihyp_2d(
            self.gm, self.scan_xy, hyps, kernel="cauchy", l_char=2.0,
            coarse_to_fine=False, compute_polar=True, backend="cpp",
        )
        mh_py = acc.csm_icp_multihyp_2d(
            self.gm, self.scan_xy, hyps, kernel="cauchy", l_char=2.0,
            coarse_to_fine=False, compute_polar=True, backend="numpy",
        )
        self.assertEqual(mh_cpp["best_idx"], mh_py["best_idx"])
        self.assertEqual(mh_cpp["n_valid"], mh_py["n_valid"])
        self.assertIsNotNone(mh_cpp["best"])
        self.assertLess(math.hypot(mh_cpp["best"]["pose"][0] - self.true_pose[0],
                                   mh_cpp["best"]["pose"][1] - self.true_pose[1]), 0.05)

        # Coarse-to-fine (0.90 -> 0.45 -> 0.20 m) pulls in a 0.65 m offset seed where gate=0.20 alone fails
        far_hyps = np.array([
            self.true_pose + np.array([2.5, 2.0, 1.6]),
            self.true_pose + np.array([0.62, -0.48, 0.10]),
        ], dtype=np.float64)
        mh_c2f = acc.csm_icp_multihyp_2d(
            self.gm, self.scan_xy, far_hyps, kernel="gm", l_char=2.0,
            coarse_to_fine=True, compute_polar=True, backend="cpp",
        )
        self.assertEqual(mh_c2f["best_idx"], 1)
        self.assertIsNotNone(mh_c2f["best"])
        self.assertLess(math.hypot(mh_c2f["best"]["pose"][0] - self.true_pose[0],
                                   mh_c2f["best"]["pose"][1] - self.true_pose[1]), 0.05)

    def test_gridmap_thick_wall_tables_and_edt_normals_parity(self):
        if hasattr(self.gm, "_thick_tables"):
            delattr(self.gm, "_thick_tables")
        q_ref, wl_ref = scan_loc._thick_wall_tables(self.gm)
        q_cpp, wl_cpp = acc.gridmap_thick_wall_tables(
            self.gm.occ, self.gm.normal, self.gm.linear, self.gm.origin, self.gm.res,
            cellpt=self.gm.cellpt, backend="cpp",
        )
        self.assertLess(float(np.abs(q_ref - q_cpp).max()), 1e-6)
        self.assertTrue(np.array_equal(wl_ref, wl_cpp))

        d_c, near_c, n_c, lin_c = acc.gridmap_edt_normals(self.gm.occ, self.gm.res, normal_r=0.2, backend="cpp")
        self.assertEqual(d_c.shape, self.gm.dist.shape)
        self.assertEqual(near_c.shape, self.gm.near.shape)
        self.assertLess(float(np.abs(n_c[self.gm.occ] - self.gm.normal[self.gm.occ]).max()), 1e-4)
        self.assertTrue(np.array_equal(lin_c, self.gm.linear))
        # Exact EDT check on every cell: dist(y,x) == hypot(y-near_y, x-near_x)*res and near cell is occupied
        self.assertTrue(np.all(self.gm.occ[near_c[0], near_c[1]]))
        yy, xx = np.mgrid[0:self.gm.ny, 0:self.gm.nx]
        d_check = (np.hypot(yy - near_c[0], xx - near_c[1]) * self.gm.res).astype(np.float32)
        self.assertLess(float(np.abs(d_c - d_check).max()), 1e-6)

    def test_real_auto_map_and_room2_kernel_e_parity_and_speedup(self):
        p_map = os.path.join(DATA_BENCH, "auto_map_20261216_085451.npz")
        if not os.path.isfile(p_map):
            self.skipTest("missing %s" % p_map)
        gm = scan_loc.GridMap.load(p_map, precompute_tables=False)
        t0 = time.perf_counter()
        q_ref, wl_ref = scan_loc._thick_wall_tables(gm)
        t_tw_py = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        q_cpp, wl_cpp = acc.gridmap_thick_wall_tables(
            gm.occ, gm.normal, gm.linear, gm.origin, gm.res, cellpt=gm.cellpt, backend="cpp",
        )
        t_tw_cpp = (time.perf_counter() - t0) * 1e3
        self.assertLess(float(np.abs(q_ref - q_cpp).max()), 1e-4)
        self.assertTrue(np.array_equal(wl_ref, wl_cpp))
        self.assertLess(t_tw_cpp, t_tw_py)

        # Synthetic scan extracted from auto_map walls -> ICP + polar parity & speedup
        oy, ox = np.nonzero(gm.occ)
        step = max(1, len(oy) // 80)
        L_w = np.stack([gm.origin[0] + (ox[::step] + 0.5) * gm.res,
                        gm.origin[1] + (oy[::step] + 0.5) * gm.res], axis=1)
        p0 = np.array([float(L_w[:, 0].mean()), float(L_w[:, 1].mean()), 0.25], dtype=np.float64)
        c, s = math.cos(-p0[2]), math.sin(-p0[2])
        R = np.array([[c, -s], [s, c]])
        L = (L_w - p0[:2]) @ R.T
        pr = p0 + np.array([0.10, -0.08, 0.05])
        r_py = scan_loc.icp(gm, L, pr, kernel="gm", l_char=2.0)
        r_cpp = acc.csm_icp_2d(gm, L, pr, kernel="gm", l_char=2.0, backend="cpp")
        self.assertIsNotNone(r_py)
        self.assertIsNotNone(r_cpp)
        self.assertLess(math.hypot(r_cpp["pose"][0] - r_py["pose"][0],
                                   r_cpp["pose"][1] - r_py["pose"][1]), 1e-4)
        self.assertLess(abs(scan_loc.wrap(r_cpp["pose"][2] - r_py["pose"][2])), 1e-4)
        mp = scan_loc._scan_polar_metrics(gm, L, r_cpp["pose"], n_bins=72)
        mc = acc.scan_polar_metrics(gm, L, r_cpp["pose"], n_bins=72, backend="cpp")
        self.assertAlmostEqual(mc["chamfer_gm"], mp["chamfer_gm"], places=6)
        self.assertAlmostEqual(mc["polar_pierce"], mp["polar_pierce"], places=6)


class TestGate1HardeningRegressions(unittest.TestCase):
    """Targeted regression tests for every Milestone-1 Gate-1 Critic/Challenger/Auditor finding."""

    def test_mf2_accel_searches_opt_drone_gpu(self):
        self.assertIn("/opt/drone_gpu", acc._search_dirs())

    def test_mf4_csm_search_grid_rejects_nonfinite_center_and_axes(self):
        import ctypes
        lut = np.ones((20, 20), dtype=np.float32)
        mh = acc.CsmMapHandle(lut, (0.0, 0.0), 0.1, max_depth=2, backend="cpp")
        lib, _ = acc._resolve_lib("cpp")
        self.assertIsNotNone(lib)
        try:
            scan = np.array([[0.5, 0.5], [1.0, 0.5]], dtype=np.float32)
            xs_ok = np.array([0.0, 0.1], dtype=np.float32)
            ys_ok = np.array([0.0, 0.1], dtype=np.float32)
            yaws_ok = np.array([0.0], dtype=np.float32)
            vol = np.zeros((1, 4), dtype=np.float32)
            best = acc._DroneCsmPose()
            bad_cases = [
                (float("nan"), 0.0, 0.0, xs_ok, ys_ok, yaws_ok),
                (0.0, float("inf"), 0.0, xs_ok, ys_ok, yaws_ok),
                (0.0, 0.0, float("-inf"), xs_ok, ys_ok, yaws_ok),
                (0.0, 0.0, 0.0, np.array([0.0, float("nan")], dtype=np.float32), ys_ok, yaws_ok),
                (0.0, 0.0, 0.0, xs_ok, np.array([0.0, float("inf")], dtype=np.float32), yaws_ok),
                (0.0, 0.0, 0.0, xs_ok, ys_ok, np.array([float("nan")], dtype=np.float32)),
            ]
            for cx, cy, cyaw, xs, ys, yaws in bad_cases:
                rc = lib.drone_csm_search_grid(
                    mh._ptr,
                    scan.ctypes.data_as(acc._C_F32_P), len(scan),
                    cx, cy, cyaw,
                    xs.ctypes.data_as(acc._C_F32_P), len(xs),
                    ys.ctypes.data_as(acc._C_F32_P), len(ys),
                    yaws.ctypes.data_as(acc._C_F32_P), len(yaws),
                    vol.ctypes.data_as(acc._C_F32_P),
                    ctypes.byref(best), None, 0, None, 0.1, 0.1,
                )
                self.assertEqual(rc, -1, "Failed to reject non-finite grid params (%s, %s, %s)" % (cx, cy, cyaw))
        finally:
            mh.close()

    def test_mf5_and_b6_icp_lam_min_zero_rejected_and_compute_polar_false_parity(self):
        pts = []
        for s in np.linspace(-4.0, 4.0, 160):
            pts.append((s, -3.5))
            pts.append((s, 3.5))
            pts.append((-4.0, s))
            pts.append((4.0, s))
        for s in np.linspace(-2.0, 1.5, 60):
            pts.append((1.8, s))
        pts = np.asarray(pts, dtype=np.float64)
        gm = scan_loc.GridMap.build(np.vstack([pts, pts]), res=0.05, min_hits=2, pad=1.5)
        true_pose = np.array([0.3, -0.2, 0.25], dtype=np.float64)
        c, s = math.cos(-true_pose[2]), math.sin(-true_pose[2])
        R = np.array([[c, -s], [s, c]])
        scan = ((pts[::4] - true_pose[:2]) @ R.T).astype(np.float64)

        # MF-5: explicit lam_min <= 0.0 must be rejected (ok=0 -> None)
        for bad_lm in (0.0, -1.0, float("nan"), float("inf")):
            self.assertIsNone(acc.csm_icp_2d(gm, scan, true_pose, lam_min=bad_lm, backend="cpp"))
        # Positive lam_min still succeeds
        r_pos = acc.csm_icp_2d(gm, scan, true_pose + [0.05, -0.05, 0.02], lam_min=5.0, backend="cpp")
        self.assertIsNotNone(r_pos)
        self.assertTrue(r_pos["ok"])

        # Challenger B6: compute_polar=False must yield 100% identical scores & polar=[None,...] across cpp and numpy
        hyps = np.array([
            true_pose + [0.1, -0.1, 0.05],
            true_pose + [0.5, 0.5, 0.4],
            true_pose + [2.0, -2.0, 1.5],
            [float("nan"), 0.0, 0.0],
            [0.0, float("inf"), 0.0],
        ], dtype=np.float64)
        mh_cpp = acc.csm_icp_multihyp_2d(gm, scan, hyps, compute_polar=False, backend="cpp")
        mh_np = acc.csm_icp_multihyp_2d(gm, scan, hyps, compute_polar=False, backend="numpy")
        self.assertEqual(mh_cpp["polar"], [None] * len(hyps))
        self.assertEqual(mh_np["polar"], [None] * len(hyps))
        self.assertEqual(mh_cpp["best_idx"], mh_np["best_idx"])
        self.assertEqual(mh_cpp["n_valid"], mh_np["n_valid"])
        for sc_c, sc_n in zip(mh_cpp["scores"], mh_np["scores"]):
            self.assertAlmostEqual(sc_c, sc_n, places=6)

    def test_mf6_gridmap_nonfinite_normal_r_and_large_dense_float64_pca(self):
        occ10 = np.zeros((10, 10), dtype=np.uint8)
        occ10[5, :] = 1
        # Direct C ABI must return -1 for non-finite / negative normal_r
        lib, _ = acc._resolve_lib("cpp")
        self.assertIsNotNone(lib)
        dist = np.empty((10, 10), dtype=np.float32)
        ny_a = np.empty((10, 10), dtype=np.int32)
        nx_a = np.empty((10, 10), dtype=np.int32)
        nrm = np.empty((10, 10, 2), dtype=np.float32)
        lin = np.empty((10, 10), dtype=np.uint8)
        for bad_nr in (-1.0, float("nan"), float("inf"), float("-inf")):
            rc = lib.drone_gridmap_edt_normals(
                occ10.ctypes.data_as(acc._C_U8_P), 10, 10, 0.05, bad_nr,
                dist.ctypes.data_as(acc._C_F32_P),
                ny_a.ctypes.data_as(acc._C_I32_P),
                nx_a.ctypes.data_as(acc._C_I32_P),
                nrm.ctypes.data_as(acc._C_F32_P),
                lin.ctypes.data_as(acc._C_U8_P),
            )
            self.assertEqual(rc, -1, "C ABI accepted invalid normal_r=%r" % (bad_nr,))
        # Huge finite normal_r must clamp safely and return 0 with finite outputs
        rc_huge = lib.drone_gridmap_edt_normals(
            occ10.ctypes.data_as(acc._C_U8_P), 10, 10, 0.05, 1e9,
            dist.ctypes.data_as(acc._C_F32_P),
            ny_a.ctypes.data_as(acc._C_I32_P),
            nx_a.ctypes.data_as(acc._C_I32_P),
            nrm.ctypes.data_as(acc._C_F32_P),
            lin.ctypes.data_as(acc._C_U8_P),
        )
        self.assertEqual(rc_huge, 0)
        self.assertTrue(np.all(np.isfinite(dist)) and np.all(np.isfinite(nrm)))

        # Non-finite / huge normals in thick_wall_tables must stay 100% finite
        bad_norm = np.zeros((10, 10, 2), dtype=np.float32)
        bad_norm[5, 0:3, 0] = np.inf
        bad_norm[5, 3:6, 1] = np.nan
        bad_norm[5, 6:10, 0] = 1e30
        q_bad, wl_bad = acc.gridmap_thick_wall_tables(
            occ10, bad_norm, np.zeros((10, 10), dtype=np.uint8), (0.0, 0.0), 0.05, backend="cpp",
        )
        self.assertTrue(np.all(np.isfinite(q_bad)))
        self.assertEqual(wl_bad.shape, (10, 10))

        # Dense 600x600 all-occupied grid: interior 9x9 neighborhoods are symmetric -> ZERO linear cells!
        occ600 = np.ones((600, 600), dtype=np.uint8)
        d6, _, n6, l6 = acc.gridmap_edt_normals(occ600, 0.05, normal_r=0.2, backend="cpp")
        self.assertTrue(np.all(np.isfinite(d6)) and np.all(np.isfinite(n6)))
        self.assertEqual(int(np.count_nonzero(l6[10:-10, 10:-10])), 0)

    def test_b5_mf7_minors_vpi_aliasing_sig_empty_and_class_api(self):
        # 1. Empty 0x0 image must return immediately without OpenCV hang
        tr_cv = vpi_backend.VpiPyrLKTracker(64, 48, prefer_vpi=False)
        pts = np.array([[[20.0, 20.0]], [[30.0, 25.0]]], dtype=np.float32)
        t0 = time.perf_counter()
        nxt0, st0, err0 = tr_cv.track(np.zeros((0, 0), np.uint8), np.zeros((0, 0), np.uint8), pts)
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertEqual(nxt0.shape, pts.shape)
        self.assertTrue(np.all(st0 == 0))
        self.assertIsNone(err0)
        r0 = vpi_backend.vic_rescale_u8(np.zeros((0, 0), np.uint8), 16, 12, prefer_vpi=False)
        self.assertEqual(r0.shape, (12, 16))

        # 2. Keyframe pool-slot non-aliasing + vignetted interior mutation detection
        class _Ctx(object):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        class _Arr(object):
            def __init__(self, a): self._a = np.asarray(a).copy()
            def cpu(self): return self._a

        class _LockBuf(object):
            def __init__(self, buf): self._buf = buf
            def __enter__(self): return self._buf
            def __exit__(self, *a): return False

        class _LiveImg(object):
            def __init__(self, size, fmt):
                self._buf = np.zeros((size[1], size[0]), dtype=np.uint8)
            def lock_cpu(self):
                return _LockBuf(self._buf)
            def gaussian_pyramid(self, levels):
                return {"buf_ref": self._buf, "snapshot": self._buf.copy(), "levels": levels}

        class _Stream(_Ctx):
            def sync(self): pass

        observed = []

        class _MockFnVpi(object):
            class Backend(object):
                CUDA = _Ctx()
            class Format(object):
                U8 = 1
            Stream = _Stream
            Image = _LiveImg
            @staticmethod
            def asarray(a): return _Arr(a)
            @staticmethod
            def optflow_pyr_lk(p0, p1, pts0, pts_est, window=15, num_iters=20, epsilon=0.03):
                observed.append((
                    int(p0["buf_ref"].mean()), int(p0["snapshot"].mean()),
                    int(p1["buf_ref"].mean()), int(p1["snapshot"].mean()),
                    p0["buf_ref"] is p1["buf_ref"],
                ))
                return _Arr(pts_est._a), _Arr(np.zeros(len(pts0._a), dtype=np.uint8))

        old_vpi = vpi_backend._vpi
        try:
            vpi_backend._vpi = _MockFnVpi
            tr = vpi_backend.VpiPyrLKTracker(64, 48, win_size=15, max_level=3, prefer_vpi=True)
            g0 = np.full((48, 64), 50, dtype=np.uint8)
            g1 = np.full((48, 64), 70, dtype=np.uint8)
            g2 = np.full((48, 64), 90, dtype=np.uint8)
            tr.track(g0, g1, pts)
            tr.track(g0, g2, pts)
            p0_live, p0_snap, p1_live, p1_snap, same_buf = observed[-1]
            self.assertFalse(same_buf, "Keyframe call aliased pyr_prev and pyr_curr Image buffers!")
            self.assertEqual(p0_live, 50)
            self.assertEqual(p0_snap, 50)
            self.assertEqual(p1_live, 90)
            self.assertEqual(len(tr._vpi_img_pool), 2)

            # Vignetted interior mutation (black corners + identical center pixel) must invalidate cache!
            tr.reset()
            observed.clear()
            buf = np.zeros((48, 64), dtype=np.uint8)
            buf[10:38, 10:54] = 100
            buf[24, 32] = 42
            g_other = np.full((48, 64), 120, dtype=np.uint8)
            tr.track(buf, g_other, pts)
            misses_before = tr.pyr_cache_misses
            buf[10:38, 10:54] = 200
            buf[24, 32] = 42
            tr.track(buf, g_other, pts)
            self.assertEqual(tr.pyr_cache_misses, misses_before + 1, "Mutated interior buffer falsely hit cache!")
            self.assertEqual(observed[-1][1], int(buf.mean()))

            # 3. VPI 1.2 real `vpi.OpticalFlowPyrLK` class API support (MF-7)
            cls_stats = {"inits": 0, "calls": 0, "updates": 0, "same_bufs": 0}

            class _OptFlowCls(object):
                def __init__(self, prev_img, prev_pts, levels):
                    cls_stats["inits"] += 1
                    self._prev = prev_img
                    self._pts = prev_pts._a.copy()
                def update_features(self, new_pts):
                    cls_stats["updates"] += 1
                    self._pts = new_pts._a.copy()
                def __call__(self, curr_img, window=15, num_iters=20, epsilon=0.03):
                    cls_stats["calls"] += 1
                    if self._prev._buf is curr_img._buf:
                        cls_stats["same_bufs"] += 1
                    self._prev = curr_img
                    return _Arr(self._pts + 2.0), _Arr(np.zeros(len(self._pts), dtype=np.uint8))

            class _MockClsVpi(object):
                class Backend(object):
                    CUDA = _Ctx()
                class Format(object):
                    U8 = 1
                Stream = _Stream
                Image = _LiveImg
                OpticalFlowPyrLK = _OptFlowCls
                @staticmethod
                def asarray(a): return _Arr(a)

            vpi_backend._vpi = _MockClsVpi
            self.assertEqual(vpi_backend.probe_vpi()["pyrlk_api"], "class")
            tr_cls = vpi_backend.VpiPyrLKTracker(64, 48, win_size=15, max_level=3, prefer_vpi=True)
            self.assertTrue(tr_cls.use_vpi)
            nxt1, st1, _ = tr_cls.track(g0, g1, pts)
            self.assertTrue(np.all(st1 == 1))
            self.assertAlmostEqual(float(nxt1[0, 0, 0] - pts[0, 0, 0]), 2.0, places=5)
            # Sequential frame (g1 -> g2) reuses OpticalFlowPyrLK via update_features!
            tr_cls.track(g1, g2, pts)
            self.assertEqual(cls_stats["inits"], 1)
            self.assertEqual(cls_stats["updates"], 1)
            # Keyframe jump (g0 -> g2) cleanly re-initializes with distinct buffers!
            tr_cls.track(g0, g2, pts)
            self.assertEqual(cls_stats["inits"], 2)
            self.assertEqual(cls_stats["calls"], 3)
            self.assertEqual(cls_stats["same_bufs"], 0)
        finally:
            vpi_backend._vpi = old_vpi

    def test_nth1_nth2_belly_nonfinite_pts_and_ir_inplace_aliasing(self):
        import ctypes
        rng = np.random.RandomState(31)
        g0 = rng.randint(20, 200, size=(64, 80), dtype=np.uint8)
        g1 = g0.copy()
        bad_pts = np.array([
            [float("nan"), 20.0],
            [20.0, float("inf")],
            [float("-inf"), 20.0],
            [1e20, 20.0],
            [30.0, 30.0],
        ], dtype=np.float32)
        eigs = acc.belly_local_min_eig(g0, bad_pts, blur3=True, backend="cpp")
        self.assertTrue(np.all(np.isfinite(eigs)))
        self.assertTrue(np.all(eigs[:4] == 0.0))
        ncc = acc.belly_patch_ncc(g0, g1, bad_pts, bad_pts, half=2, backend="cpp")
        self.assertTrue(np.all(np.isfinite(ncc)))
        self.assertTrue(np.all(ncc[:4] == 0.0))
        self.assertGreater(float(ncc[4]), 0.99)

        # NTH-2: in-place src1 == dst1 aliasing in drone_ir_process_pair_u8 with glare soft-clamp
        lib, _ = acc._resolve_lib("cpp")
        self.assertIsNotNone(lib)
        img = rng.randint(30, 180, size=(240, 320), dtype=np.uint8)
        img[80:110, 120:160] = 253
        lut = np.clip(np.linspace(10, 230, 256), 0, 255).astype(np.uint8)

        # Out-of-place reference
        ref_dst1 = np.empty_like(img)
        ref_dst2 = np.empty_like(img)
        m_ref = acc._DroneIrMetrics()
        rc_ref = lib.drone_ir_process_pair_u8(
            img.ctypes.data_as(acc._C_U8_P), img.ctypes.data_as(acc._C_U8_P),
            ref_dst1.ctypes.data_as(acc._C_U8_P), ref_dst2.ctypes.data_as(acc._C_U8_P),
            320, 240, lut.ctypes.data_as(acc._C_U8_P),
            1.2, 8, 8, 248, 0.05, 0.02, 0.15, 1,
            32, 60, 288, 210, 1, ctypes.byref(m_ref),
        )
        self.assertEqual(rc_ref, 0)
        self.assertEqual(m_ref.glare_applied, 1)

        # In-place (src1 == dst1, src2 == dst2)
        in1 = img.copy()
        in2 = img.copy()
        m_in = acc._DroneIrMetrics()
        rc_in = lib.drone_ir_process_pair_u8(
            in1.ctypes.data_as(acc._C_U8_P), in2.ctypes.data_as(acc._C_U8_P),
            in1.ctypes.data_as(acc._C_U8_P), in2.ctypes.data_as(acc._C_U8_P),
            320, 240, lut.ctypes.data_as(acc._C_U8_P),
            1.2, 8, 8, 248, 0.05, 0.02, 0.15, 1,
            32, 60, 288, 210, 1, ctypes.byref(m_in),
        )
        self.assertEqual(rc_in, 0)
        self.assertEqual(m_in.glare_applied, 1)
        self.assertEqual(m_in.glare_pixels, m_ref.glare_pixels)
        self.assertAlmostEqual(m_in.texture_score, m_ref.texture_score, places=5)
        self.assertTrue(np.array_equal(in1, ref_dst1))
        self.assertTrue(np.array_equal(in2, ref_dst2))


if __name__ == "__main__":
    unittest.main()
