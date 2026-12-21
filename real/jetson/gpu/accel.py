"""Python 3.6 ctypes bindings for real/jetson/gpu/ (Maxwell sm_53 CUDA -> C++14 CPU -> NumPy/OpenCV).

Backend selection (environment variable DRONE_GPU_BACKEND):
  - "auto" (default): try libdrone_gpu_cuda.so -> libdrone_gpu_cpu.so -> pure NumPy/OpenCV
  - "cuda":           require libdrone_gpu_cuda.so (else fall back cleanly if unavailable unless strict)
  - "cpp":            use libdrone_gpu_cpu.so (C++14 + NEON/AVX2)
  - "cpu" / "numpy":  force pure-Python NumPy/OpenCV fallback (for parity testing)

Thread-safe, import-safe without CUDA or OpenCV, strictly Python 3.6 compatible.
"""
import ctypes
import math
import os
import time

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

_UNKNOWN = 65535
_DIR = os.path.dirname(os.path.abspath(__file__))


class _DroneIrMetrics(ctypes.Structure):
    _fields_ = [
        ("p50_roi", ctypes.c_float),
        ("sat_frac_roi", ctypes.c_float),
        ("mean_full", ctypes.c_float),
        ("grad_score", ctypes.c_float),
        ("texture_score", ctypes.c_float),
        ("left_richness", ctypes.c_float),
        ("center_richness", ctypes.c_float),
        ("right_richness", ctypes.c_float),
        ("fast_corner_est", ctypes.c_int32),
        ("glare_pixels", ctypes.c_int32),
        ("glare_applied", ctypes.c_int32),
        ("grid_richness", ctypes.c_float * 20),
    ]


class _DroneCsmPose(ctypes.Structure):
    _fields_ = [
        ("score", ctypes.c_float),
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("yaw", ctypes.c_float),
    ]


class _DroneDepthConfig(ctypes.Structure):
    _fields_ = [
        ("fx", ctypes.c_float),
        ("fy", ctypes.c_float),
        ("cx", ctypes.c_float),
        ("cy", ctypes.c_float),
        ("calib_w", ctypes.c_int),
        ("calib_h", ctypes.c_int),
        ("step", ctypes.c_int),
        ("inc_deg", ctypes.c_float),
        ("n_bins", ctypes.c_int),
        ("off_deg", ctypes.c_float),
        ("rmin", ctypes.c_float),
        ("rmax", ctypes.c_float),
        ("rmax_clear", ctypes.c_float),
        ("above", ctypes.c_float),
        ("floor_margin", ctypes.c_float),
        ("floor_slope", ctypes.c_float),
        ("mount_pitch_rad", ctypes.c_float),
        ("cam_dx", ctypes.c_float),
        ("cam_dz", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("kth", ctypes.c_int),
        ("min_pts", ctypes.c_int),
        ("fly_grad_mm", ctypes.c_int),
        ("fly_rel_frac", ctypes.c_float),
        ("fly_min_nbrs", ctypes.c_int),
        ("ir_sat_thr", ctypes.c_int),
    ]


_C_U8_P = ctypes.POINTER(ctypes.c_uint8)
_C_U16_P = ctypes.POINTER(ctypes.c_uint16)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_F64_P = ctypes.POINTER(ctypes.c_double)

_ICP_KERNEL_CAUCHY = 0
_ICP_KERNEL_GM = 1


class _DroneIcpMapView(ctypes.Structure):
    _fields_ = [
        ("nx", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("origin_x", ctypes.c_double),
        ("origin_y", ctypes.c_double),
        ("res", ctypes.c_double),
        ("dist_flat", _C_F32_P),
        ("oid_flat", _C_I32_P),
        ("n_occ", ctypes.c_int32),
        ("qx", _C_F64_P),
        ("qy", _C_F64_P),
        ("nx_a", _C_F64_P),
        ("ny_a", _C_F64_P),
        ("n_ok", _C_U8_P),
        ("nnx", _C_F64_P),
        ("nny", _C_F64_P),
        ("lu_base", _C_U8_P),
        ("occ_pts_xy", _C_F64_P),
        ("n_occ_pts", ctypes.c_int32),
    ]


class _DroneIcpConfig(ctypes.Structure):
    _fields_ = [
        ("iters", ctypes.c_int32),
        ("gate", ctypes.c_double),
        ("c", ctypes.c_double),
        ("has_lam_min", ctypes.c_int32),
        ("lam_min", ctypes.c_double),
        ("sigma_r", ctypes.c_double),
        ("l_char", ctypes.c_double),
        ("min_pts", ctypes.c_int32),
        ("kernel_id", ctypes.c_int32),
        ("zhang_remap", ctypes.c_int32),
    ]


class _DroneIcpResult(ctypes.Structure):
    _fields_ = [
        ("ok", ctypes.c_int32),
        ("rank", ctypes.c_int32),
        ("n_use", ctypes.c_int32),
        ("n_d10", ctypes.c_int32),
        ("n_d50", ctypes.c_int32),
        ("iters", ctypes.c_int32),
        ("has_u_perp", ctypes.c_int32),
        ("pose", ctypes.c_double * 3),
        ("cov", ctypes.c_double * 9),
        ("inl10", ctypes.c_double),
        ("med_res", ctypes.c_double),
        ("rmse", ctypes.c_double),
        ("lam", ctypes.c_double * 3),
        ("lxy", ctypes.c_double * 2),
        ("thr", ctypes.c_double),
        ("u_perp", ctypes.c_double * 2),
    ]


class _DronePolarMetrics(ctypes.Structure):
    _fields_ = [
        ("n_L", ctypes.c_int32),
        ("n_inl10", ctypes.c_int32),
        ("n_inl15", ctypes.c_int32),
        ("az_sectors", ctypes.c_int32),
        ("polar_nb", ctypes.c_int32),
        ("inl10", ctypes.c_double),
        ("inl15", ctypes.c_double),
        ("chamfer_gm", ctypes.c_double),
        ("med_res", ctypes.c_double),
        ("oob_frac", ctypes.c_double),
        ("polar_agree", ctypes.c_double),
        ("polar_pierce", ctypes.c_double),
        ("polar_short", ctypes.c_double),
        ("polar_conflict", ctypes.c_double),
        ("polar_miss_env", ctypes.c_double),
    ]


class _DroneMultiHypConfig(ctypes.Structure):
    _fields_ = [
        ("use_coarse_to_fine", ctypes.c_int32),
        ("n_stages", ctypes.c_int32),
        ("stage_gates", ctypes.c_double * 4),
        ("stage_iters", ctypes.c_int32 * 4),
        ("compute_polar", ctypes.c_int32),
        ("polar_bins", ctypes.c_int32),
        ("min_rank", ctypes.c_int32),
        ("polar_pierce_weight", ctypes.c_double),
        ("max_polar_pierce", ctypes.c_double),
    ]


def _bind_lib(lib):
    """Attach exact ctypes argtypes/restypes matching drone_gpu_api.h."""
    lib.drone_gpu_abi_version.argtypes = []
    lib.drone_gpu_abi_version.restype = ctypes.c_int
    lib.drone_gpu_capabilities.argtypes = []
    lib.drone_gpu_capabilities.restype = ctypes.c_uint32
    lib.drone_gpu_backend_name.argtypes = []
    lib.drone_gpu_backend_name.restype = ctypes.c_char_p
    lib.drone_gpu_device_info.argtypes = [
        ctypes.c_char_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.drone_gpu_device_info.restype = ctypes.c_int
    if hasattr(lib, "drone_gpu_shutdown"):
        lib.drone_gpu_shutdown.argtypes = []
        lib.drone_gpu_shutdown.restype = ctypes.c_int

    lib.drone_ir_roi_metrics_u8.argtypes = [
        _C_U8_P, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(_DroneIrMetrics),
    ]
    lib.drone_ir_roi_metrics_u8.restype = ctypes.c_int

    lib.drone_ir_lut_clahe_u8.argtypes = [
        _C_U8_P, _C_U8_P, ctypes.c_int, ctypes.c_int,
        _C_U8_P,
        ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float,
        _C_I32_P, _C_I32_P,
    ]
    lib.drone_ir_lut_clahe_u8.restype = ctypes.c_int

    lib.drone_ir_process_pair_u8.argtypes = [
        _C_U8_P, _C_U8_P, _C_U8_P, _C_U8_P,
        ctypes.c_int, ctypes.c_int,
        _C_U8_P,
        ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_DroneIrMetrics),
    ]
    lib.drone_ir_process_pair_u8.restype = ctypes.c_int

    lib.drone_mask_saturated_depth_u16.argtypes = [
        _C_U16_P, _C_U8_P, _C_U16_P, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, _C_F32_P,
    ]
    lib.drone_mask_saturated_depth_u16.restype = ctypes.c_int

    lib.drone_csm_map_create.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int,
    ]
    lib.drone_csm_map_create.restype = ctypes.c_void_p
    lib.drone_csm_map_destroy.argtypes = [ctypes.c_void_p]
    lib.drone_csm_map_destroy.restype = None

    lib.drone_csm_search_grid.argtypes = [
        ctypes.c_void_p,
        _C_F32_P, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        _C_F32_P, ctypes.c_int,
        _C_F32_P, ctypes.c_int,
        _C_F32_P, ctypes.c_int,
        _C_F32_P,
        ctypes.POINTER(_DroneCsmPose),
        ctypes.POINTER(_DroneCsmPose), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ctypes.c_float, ctypes.c_float,
    ]
    lib.drone_csm_search_grid.restype = ctypes.c_int

    lib.drone_csm_bnb_score_nodes.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        _C_I32_P, _C_I32_P, ctypes.c_int, ctypes.c_int,
        _C_I32_P, _C_I32_P, _C_I32_P, ctypes.c_int,
        _C_F32_P,
    ]
    lib.drone_csm_bnb_score_nodes.restype = ctypes.c_int

    lib.drone_csm_bnb_search.argtypes = [
        ctypes.c_void_p,
        _C_F32_P, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.POINTER(_DroneCsmPose), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(_DroneCsmPose), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ]
    lib.drone_csm_bnb_search.restype = ctypes.c_int

    lib.drone_depth_obstacles_u16.argtypes = [
        _C_U16_P, _C_U8_P, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(_DroneDepthConfig),
        _C_U16_P, _C_I32_P,
    ]
    lib.drone_depth_obstacles_u16.restype = ctypes.c_int

    lib.drone_depth_virtual_lidar_u16.argtypes = [
        _C_U16_P, _C_U8_P, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(_DroneDepthConfig),
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int,
        _C_F32_P, _C_F32_P, _C_F32_P,
        ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.drone_depth_virtual_lidar_u16.restype = ctypes.c_int

    lib.drone_belly_local_min_eig_u8.argtypes = [
        _C_U8_P, ctypes.c_int, ctypes.c_int,
        _C_F32_P, ctypes.c_int, ctypes.c_int, _C_F32_P,
    ]
    lib.drone_belly_local_min_eig_u8.restype = ctypes.c_int

    lib.drone_belly_patch_ncc_u8.argtypes = [
        _C_U8_P, _C_U8_P, ctypes.c_int, ctypes.c_int,
        _C_F32_P, _C_F32_P, ctypes.c_int, ctypes.c_int, _C_F32_P,
    ]
    lib.drone_belly_patch_ncc_u8.restype = ctypes.c_int

    lib.drone_belly_specular_mask_u8.argtypes = [
        _C_U8_P, _C_U8_P, ctypes.c_int, ctypes.c_int,
        _C_U8_P, _C_U8_P, _C_F32_P, _C_I32_P,
    ]
    lib.drone_belly_specular_mask_u8.restype = ctypes.c_int

    if hasattr(lib, "drone_csm_icp_2d"):
        lib.drone_csm_icp_2d.argtypes = [
            ctypes.POINTER(_DroneIcpMapView),
            _C_F64_P, ctypes.c_int,
            _C_F64_P,
            ctypes.POINTER(_DroneIcpConfig),
            ctypes.POINTER(_DroneIcpResult),
        ]
        lib.drone_csm_icp_2d.restype = ctypes.c_int

    if hasattr(lib, "drone_scan_polar_metrics"):
        lib.drone_scan_polar_metrics.argtypes = [
            ctypes.POINTER(_DroneIcpMapView),
            _C_F64_P, ctypes.c_int,
            _C_F64_P,
            ctypes.c_int,
            ctypes.POINTER(_DronePolarMetrics),
        ]
        lib.drone_scan_polar_metrics.restype = ctypes.c_int

    if hasattr(lib, "drone_csm_icp_multihyp_2d"):
        lib.drone_csm_icp_multihyp_2d.argtypes = [
            ctypes.POINTER(_DroneIcpMapView),
            _C_F64_P, ctypes.c_int,
            _C_F64_P, ctypes.c_int,
            ctypes.POINTER(_DroneIcpConfig),
            ctypes.POINTER(_DroneMultiHypConfig),
            ctypes.POINTER(_DroneIcpResult),
            ctypes.POINTER(_DronePolarMetrics),
            _C_F64_P,
            _C_I32_P,
            _C_I32_P,
        ]
        lib.drone_csm_icp_multihyp_2d.restype = ctypes.c_int

    if hasattr(lib, "drone_gridmap_thick_wall_tables"):
        lib.drone_gridmap_thick_wall_tables.argtypes = [
            _C_U8_P, _C_F32_P, _C_U8_P, _C_F32_P,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _C_F64_P, _C_U8_P,
        ]
        lib.drone_gridmap_thick_wall_tables.restype = ctypes.c_int

    if hasattr(lib, "drone_gridmap_edt_normals"):
        lib.drone_gridmap_edt_normals.argtypes = [
            _C_U8_P, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            _C_F32_P, _C_I32_P, _C_I32_P, _C_F32_P, _C_U8_P,
        ]
        lib.drone_gridmap_edt_normals.restype = ctypes.c_int

    return lib


_LIB_CACHE = {}


def _search_dirs():
    dirs = [_DIR]
    # When imported from ~/drone_ws/scripts/gpu on Jetson host, also discover ~/drone_ws/gpu
    parent_gpu = os.path.abspath(os.path.join(_DIR, "..", "..", "gpu"))
    if parent_gpu not in dirs and os.path.isdir(parent_gpu):
        dirs.append(parent_gpu)
    env_dir = os.environ.get("DRONE_GPU_LIB_DIR", "").strip()
    if env_dir and env_dir not in dirs:
        dirs.append(env_dir)
    if "/opt/drone_gpu" not in dirs:
        dirs.append("/opt/drone_gpu")
    return dirs


def _try_load(so_name):
    if so_name in _LIB_CACHE:
        return _LIB_CACHE[so_name]
    for d in _search_dirs():
        path = os.path.join(d, so_name)
        if os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                _bind_lib(lib)
                if lib.drone_gpu_abi_version() == 1:
                    _LIB_CACHE[so_name] = lib
                    return lib
            except OSError:
                continue
    _LIB_CACHE[so_name] = None
    return None


def _resolve_lib(backend=None):
    mode = (backend if backend is not None else os.environ.get("DRONE_GPU_BACKEND", "auto")).strip().lower()
    if mode in ("cpu", "numpy", "python", "none"):
        return None, "numpy"
    if mode == "cuda":
        lib = _try_load("libdrone_gpu_cuda.so")
        if lib is not None:
            return lib, "cuda_sm53"
        lib = _try_load("libdrone_gpu_cpu.so")
        return (lib, "cpp_cpu") if lib is not None else (None, "numpy")
    if mode == "cpp":
        lib = _try_load("libdrone_gpu_cpu.so")
        return (lib, "cpp_cpu") if lib is not None else (None, "numpy")
    # auto
    lib = _try_load("libdrone_gpu_cuda.so")
    if lib is not None:
        return lib, "cuda_sm53"
    lib = _try_load("libdrone_gpu_cpu.so")
    if lib is not None:
        return lib, "cpp_cpu"
    return None, "numpy"


def get_backend(backend=None):
    """Return active backend name: 'cuda_sm53', 'cpp_cpu', or 'numpy'."""
    _, name = _resolve_lib(backend)
    return name


def backend_info(backend=None):
    """Return detailed dict describing active backend, capabilities, and device info."""
    lib, name = _resolve_lib(backend)
    info = {
        "backend": name,
        "abi_version": 0,
        "capabilities": 0,
        "device_name": "NumPy/OpenCV Python fallback",
        "cc_major": 0,
        "cc_minor": 0,
        "sm_count": 0,
        "total_mem_mb": 0.0,
    }
    if lib is not None:
        info["abi_version"] = int(lib.drone_gpu_abi_version())
        info["capabilities"] = int(lib.drone_gpu_capabilities())
        buf = ctypes.create_string_buffer(128)
        maj = ctypes.c_int(0)
        mn = ctypes.c_int(0)
        sms = ctypes.c_int(0)
        mem = ctypes.c_size_t(0)
        if lib.drone_gpu_device_info(buf, 128, ctypes.byref(maj), ctypes.byref(mn),
                                     ctypes.byref(sms), ctypes.byref(mem)) == 0:
            info["device_name"] = buf.value.decode("utf-8", errors="replace")
            info["cc_major"] = int(maj.value)
            info["cc_minor"] = int(mn.value)
            info["sm_count"] = int(sms.value)
            info["total_mem_mb"] = float(mem.value) / (1024.0 * 1024.0)
    return info


def _metrics_struct_to_dict(m):
    return {
        "p50_roi": float(m.p50_roi),
        "sat_frac_roi": float(m.sat_frac_roi),
        "mean_full": float(m.mean_full),
        "grad_score": float(m.grad_score),
        "texture_score": float(m.texture_score),
        "left_richness": float(m.left_richness),
        "center_richness": float(m.center_richness),
        "right_richness": float(m.right_richness),
        "fast_corner_est": int(m.fast_corner_est),
        "glare_pixels": int(m.glare_pixels),
        "glare_applied": bool(m.glare_applied),
        "grid_richness": [float(m.grid_richness[i]) for i in range(20)],
    }


# ---------------------------------------------------------------------------
# Kernel A: IR Photometric LUT + CLAHE + ROI/Texture Metrics + Sat Depth Mask
# ---------------------------------------------------------------------------

def ir_roi_metrics(img_u8, roi, compute_grad=False, compute_texture=True, backend=None):
    """ROI median/sat/mean + optional Zhang Sobel gradient + 4x5 visual texture richness."""
    arr = np.ascontiguousarray(img_u8, dtype=np.uint8)
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
    lib, _ = _resolve_lib(backend)
    if lib is not None and arr.size > 0:
        out = _DroneIrMetrics()
        rc = lib.drone_ir_roi_metrics_u8(
            arr.ctypes.data_as(_C_U8_P), w, h,
            x0, y0, x1, y1,
            1 if compute_grad else 0,
            1 if compute_texture else 0,
            ctypes.byref(out),
        )
        if rc == 0:
            return _metrics_struct_to_dict(out)

    # Pure-NumPy/OpenCV fallback
    sub = arr[y0:y1:4, x0:x1:4]
    tot = int(sub.size)
    if tot > 0:
        hist = np.bincount(sub.ravel(), minlength=256)
        csum = np.cumsum(hist)
        mid = tot // 2
        if tot & 1:
            p50 = float(np.searchsorted(csum, mid + 1))
        else:
            p50 = 0.5 * (float(np.searchsorted(csum, mid)) + float(np.searchsorted(csum, mid + 1)))
        sat = float(int(hist[250:].sum())) / float(tot)
    else:
        p50, sat = float("nan"), 0.0
    mean_full = float(arr[::4, ::4].mean()) if arr.size else float("nan")

    grad_score = float("nan")
    if compute_grad and cv2 is not None and sub.shape[0] >= 3 and sub.shape[1] >= 3:
        gx = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.magnitude(gx, gy)
        sat_m = cv2.dilate((sub >= 250).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        gmag[sat_m] = 0.0
        flat = np.sort(gmag.ravel())
        k0 = int(0.70 * flat.size)
        grad_score = float(flat[k0:].mean()) if k0 < flat.size else 0.0

    grid_rich = [0.0] * 20
    tex = left_r = center_r = right_r = 0.0
    fast_est = 0
    if compute_texture and w >= 32 and h >= 32:
        hh, hw = h // 2, w // 2
        # Exact 2x2 box-averaged half-res image matching ir_tone_cpu.cpp
        a2 = arr[:2 * hh, :2 * hw].astype(np.int32)
        half_u8 = ((a2[0::2, 0::2] + a2[0::2, 1::2] + a2[1::2, 0::2] + a2[1::2, 1::2] + 2) >> 2).astype(np.uint8)
        # Stride-2 grid matching C++ (y in 3..hh-4 step 2, x in 3..hw-4 step 2)
        ys_s = np.arange(3, hh - 3, 2)
        xs_s = np.arange(3, hw - 3, 2)
        half_i = half_u8.astype(np.int32)
        gx_h = np.abs(half_i[ys_s[:, None], xs_s[None, :] + 1] - half_i[ys_s[:, None], xs_s[None, :] - 1])
        gy_h = np.abs(half_i[ys_s[:, None] + 1, xs_s[None, :]] - half_i[ys_s[:, None] - 1, xs_s[None, :]])
        gsum = gx_h + gy_h
        cell_y = np.clip((ys_s * 4) // hh, 0, 3)
        cell_x = np.clip((xs_s * 5) // hw, 0, 4)

        # Exact vectorized FAST-9 Bresenham circle check matching ir_tone_cpu.cpp bit-for-bit
        _f_dx = (0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1)
        _f_dy = (-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3)
        p = half_i[ys_s[:, None], xs_s[None, :]]
        hi, lo = p + 10, p - 10
        m_hi = np.zeros(p.shape, dtype=np.uint32)
        m_lo = np.zeros(p.shape, dtype=np.uint32)
        for k in range(16):
            vk = half_i[(ys_s + _f_dy[k])[:, None], (xs_s + _f_dx[k])[None, :]]
            bit = np.uint32(1 << k)
            m_hi |= np.where(vk > hi, bit, np.uint32(0))
            m_lo |= np.where(vk < lo, bit, np.uint32(0))
        h32 = m_hi | (m_hi << np.uint32(16))
        hh_m = h32 & (h32 >> np.uint32(1))
        hh_m &= (hh_m >> np.uint32(2))
        hh_m &= (hh_m >> np.uint32(4))
        l32 = m_lo | (m_lo << np.uint32(16))
        ll_m = l32 & (l32 >> np.uint32(1))
        ll_m &= (ll_m >> np.uint32(2))
        ll_m &= (ll_m >> np.uint32(4))
        cmask = (p < 248) & ((((hh_m & (h32 >> np.uint32(8))) | (ll_m & (l32 >> np.uint32(8)))) & np.uint32(0xFFFF)) != 0)
        cell_corners = [0] * 20
        tot_c = 0
        for gy_i in range(4):
            ym = (cell_y == gy_i)
            for gx_i in range(5):
                xm = (cell_x == gx_i)
                c_n = int(np.count_nonzero(cmask[np.ix_(ym, xm)]))
                cell_corners[gy_i * 5 + gx_i] = c_n
                tot_c += c_n
        fast_est = tot_c * 4

        pop = 0
        for gy_i in range(4):
            ym = (cell_y == gy_i)
            for gx_i in range(5):
                xm = (cell_x == gx_i)
                cid = gy_i * 5 + gx_i
                sub_g = gsum[np.ix_(ym, xm)]
                mg = float(sub_g.mean()) if sub_g.size > 0 else 0.0
                c_score = min(1.0, float(cell_corners[cid]) / 12.0)
                g_score = min(1.0, mg / 28.0)
                rich = 100.0 * (0.65 * c_score + 0.35 * g_score)
                grid_rich[cid] = rich
                if rich >= 18.0:
                    pop += 1
        tex = (sum(grid_rich) / 20.0) * (0.5 + 0.5 * (pop / 20.0))
        left_r = sum(grid_rich[r * 5 + c] for r in range(4) for c in (0, 1)) / 8.0
        center_r = sum(grid_rich[r * 5 + 2] for r in range(4)) / 4.0
        right_r = sum(grid_rich[r * 5 + c] for r in range(4) for c in (3, 4)) / 8.0
    return {
        "p50_roi": p50,
        "sat_frac_roi": sat,
        "mean_full": mean_full,
        "grad_score": grad_score,
        "texture_score": tex,
        "left_richness": left_r,
        "center_richness": center_r,
        "right_richness": right_r,
        "fast_corner_est": int(fast_est),
        "glare_pixels": 0,
        "glare_applied": False,
        "grid_richness": grid_rich,
    }


def ir_lut_clahe(img_u8, lut256, clahe_clip=1.2, tiles=(8, 8),
                 glare_thr=248, glare_max_frac=0.05, dst=None, backend=None):
    """Fused 256-entry LUT + OpenCV-compatible tile CLAHE + glare count/bbox."""
    src = np.ascontiguousarray(img_u8, dtype=np.uint8)
    lut = np.ascontiguousarray(lut256, dtype=np.uint8).ravel()
    if lut.size != 256:
        raise ValueError("lut256 must have 256 uint8 entries")
    h, w = src.shape[:2]
    if dst is not None and dst.shape == src.shape and dst.dtype == np.uint8 and dst.flags["C_CONTIGUOUS"]:
        out = dst
    else:
        out = np.empty((h, w), dtype=np.uint8)
    lib, _ = _resolve_lib(backend)
    if lib is not None and src.size > 0:
        gcnt = ctypes.c_int32(0)
        gbbox = (ctypes.c_int32 * 4)(0, 0, 0, 0)
        rc = lib.drone_ir_lut_clahe_u8(
            src.ctypes.data_as(_C_U8_P),
            out.ctypes.data_as(_C_U8_P),
            w, h,
            lut.ctypes.data_as(_C_U8_P),
            float(clahe_clip), int(tiles[0]), int(tiles[1]),
            int(glare_thr), float(glare_max_frac),
            ctypes.byref(gcnt), gbbox,
        )
        if rc == 0:
            return out, int(gcnt.value), (int(gbbox[0]), int(gbbox[1]), int(gbbox[2]), int(gbbox[3]))

    # Pure OpenCV/NumPy fallback
    if cv2 is not None:
        mapped = cv2.LUT(src, lut)
        if clahe_clip > 0.0:
            cl = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(int(tiles[0]), int(tiles[1])))
            cl.apply(mapped, dst=out)
        else:
            np.copyto(out, mapped)
    else:
        np.copyto(out, lut[src])
    gcnt_i = 0
    bbox = (0, 0, 0, 0)
    if glare_thr > 0:
        gm = src >= int(glare_thr)
        gcnt_i = int(np.count_nonzero(gm))
        if gcnt_i > 0:
            ys, xs = np.nonzero(gm)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return out, gcnt_i, bbox


def ir_process_pair(img1_u8, img2_u8, lut256, clahe_clip=1.2, tiles=(8, 8),
                    glare_thr=248, glare_max_frac=0.05,
                    glare_blob_max_frac=0.04, glare_blob_min_density=0.2,
                    apply_glare_clamp=True, roi=None, compute_texture=True,
                    dst1=None, dst2=None, backend=None):
    """Fused stereo pair LUT + CLAHE + glare soft-clamp + ROI/texture richness."""
    s1 = np.ascontiguousarray(img1_u8, dtype=np.uint8)
    s2 = np.ascontiguousarray(img2_u8, dtype=np.uint8) if img2_u8 is not None else None
    lut = np.ascontiguousarray(lut256, dtype=np.uint8).ravel()
    h, w = s1.shape[:2]
    o1 = dst1 if (dst1 is not None and dst1.shape == s1.shape and dst1.dtype == np.uint8 and dst1.flags["C_CONTIGUOUS"]) else np.empty((h, w), dtype=np.uint8)
    if s2 is not None:
        o2 = dst2 if (dst2 is not None and dst2.shape == s2.shape and dst2.dtype == np.uint8 and dst2.flags["C_CONTIGUOUS"]) else np.empty((h, w), dtype=np.uint8)
    else:
        o2 = None
    if roi is None:
        roi = (int(round(0.10 * w)), int(round(0.25 * h)), int(round(0.90 * w)), int(round(0.875 * h)))

    lib, _ = _resolve_lib(backend)
    if lib is not None and s1.size > 0:
        met = _DroneIrMetrics()
        rc = lib.drone_ir_process_pair_u8(
            s1.ctypes.data_as(_C_U8_P),
            s2.ctypes.data_as(_C_U8_P) if s2 is not None else None,
            o1.ctypes.data_as(_C_U8_P),
            o2.ctypes.data_as(_C_U8_P) if o2 is not None else None,
            w, h,
            lut.ctypes.data_as(_C_U8_P),
            float(clahe_clip), int(tiles[0]), int(tiles[1]),
            int(glare_thr), float(glare_max_frac),
            float(glare_blob_max_frac), float(glare_blob_min_density),
            1 if apply_glare_clamp else 0,
            int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]),
            1 if compute_texture else 0,
            ctypes.byref(met),
        )
        if rc == 0:
            return o1, o2, _metrics_struct_to_dict(met)

    # Fallback via ir_lut_clahe + ir_roi_metrics
    o1, g1, _ = ir_lut_clahe(s1, lut, clahe_clip=clahe_clip, tiles=tiles,
                             glare_thr=glare_thr, glare_max_frac=glare_max_frac, dst=o1, backend="numpy")
    if s2 is not None:
        o2, _, _ = ir_lut_clahe(s2, lut, clahe_clip=clahe_clip, tiles=tiles,
                                glare_thr=glare_thr, glare_max_frac=glare_max_frac, dst=o2, backend="numpy")
    md = ir_roi_metrics(s1, roi, compute_grad=False, compute_texture=compute_texture, backend="numpy")
    md["glare_pixels"] = g1
    return o1, o2, md


def mask_saturated_depth(depth_u16, ir_u8, thr=250, grow_px=8.0, out=None, backend=None):
    """Zero depth where dilated 1/4-scale left IR >= thr; returns (depth_out, masked_frac)."""
    if depth_u16 is None or ir_u8 is None or not (0 < thr <= 255) or depth_u16.shape != ir_u8.shape:
        return depth_u16, 0.0
    d_in = np.ascontiguousarray(depth_u16, dtype=np.uint16)
    ir = np.ascontiguousarray(ir_u8, dtype=np.uint8)
    h, w = ir.shape[:2]
    if d_in.size == 0:
        return (out if out is not None else d_in), 0.0

    # Zero-sat fast path (~19 KB sample): skips 614 KB d_out allocation/copy & any GPU sync when n_sat == 0
    if not np.any(ir[::4, ::4] >= int(thr)):
        if out is not None and out.shape == d_in.shape and out.dtype == np.uint16 and out.flags["C_CONTIGUOUS"]:
            if out is not d_in:
                np.copyto(out, d_in)
            return out, 0.0
        return d_in, 0.0

    d_out = out if (out is not None and out.shape == d_in.shape and out.dtype == np.uint16 and out.flags["C_CONTIGUOUS"]) else np.empty_like(d_in)
    lib, _ = _resolve_lib(backend)
    if lib is not None:
        frac = ctypes.c_float(0.0)
        rc = lib.drone_mask_saturated_depth_u16(
            d_in.ctypes.data_as(_C_U16_P),
            ir.ctypes.data_as(_C_U8_P),
            d_out.ctypes.data_as(_C_U16_P),
            w, h, int(thr), float(grow_px), ctypes.byref(frac),
        )
        if rc == 0:
            return (d_in if frac.value == 0.0 and out is None else d_out), float(frac.value)

    # Pure-NumPy/OpenCV fallback
    sh, sw = (h + 3) // 4, (w + 3) // 4
    r = max(0, int(math.ceil(float(grow_px) / 4.0)))
    small = (ir[::4, ::4] >= int(thr)).astype(np.uint8) * 255
    if not small.any():
        if out is not None:
            np.copyto(d_out, d_in)
            return d_out, 0.0
        return d_in, 0.0
    if r > 0:
        if cv2 is not None:
            small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        else:
            sm_b = small > 0
            for _ in range(r):
                g = sm_b.copy()
                g[1:] |= sm_b[:-1]
                g[:-1] |= sm_b[1:]
                g[:, 1:] |= sm_b[:, :-1]
                g[:, :-1] |= sm_b[:, 1:]
                sm_b = g
            small = sm_b.astype(np.uint8) * 255
    np.copyto(d_out, d_in)
    ys, xs = np.nonzero(small)
    y0, y1 = int(ys.min()) * 4, min(h, (int(ys.max()) + 1) * 4)
    x0, x1 = int(xs.min()) * 4, min(w, (int(xs.max()) + 1) * 4)
    sub_m = small[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1] > 0
    m = np.repeat(np.repeat(sub_m, 4, axis=0), 4, axis=1)[:y1 - y0, :x1 - x0]
    d_out[y0:y1, x0:x1][m] = 0
    return d_out, float(np.count_nonzero(small)) / float(sh * sw)


# ---------------------------------------------------------------------------
# Kernel B: GPU / C++ Correlative Scan Matcher & BnB Pyramid
# ---------------------------------------------------------------------------

def _build_pyramids_numpy(lut_arr, max_depth):
    ny, nx = lut_arr.shape
    pad = 1 << max_depth
    ny_p, nx_p = ny + 2 * pad, nx + 2 * pad
    oob_idx = ny_p * nx_p
    cur = np.zeros((ny_p, nx_p), dtype=lut_arr.dtype)
    cur[pad:pad + ny, pad:pad + nx] = lut_arr
    levels = []
    for h in range(max_depth + 1):
        flat = np.empty(oob_idx + 1, dtype=lut_arr.dtype)
        flat[:-1] = cur.ravel()
        flat[-1] = 0
        levels.append(flat)
        if h < max_depth:
            step = 1 << h
            tmp = cur.copy()
            tmp[:, :-step] = np.maximum(cur[:, :-step], cur[:, step:])
            nxt = tmp.copy()
            nxt[:-step, :] = np.maximum(tmp[:-step, :], tmp[step:, :])
            cur = nxt
    return levels, pad, nx_p, ny_p, oob_idx


class CsmMapHandle(object):
    """Persistent map LUT + BnB max-pooled pyramid handle (GPU cudaMalloc on CUDA backend).

    Matches scan_loc.BnBPyramid / BnBPyramidU8 attributes (origin, res, inv_res, nx, ny,
    max_depth, pad, nx_p, ny_p, score_scale) so it works identically across CUDA, C++, and NumPy.
    """

    def __init__(self, lut, origin, res, max_depth=5, score_scale=None, backend=None):
        arr = np.asarray(lut)
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError("lut must be a non-empty 2D array (ny, nx)")
        self.is_u8 = (arr.dtype == np.uint8)
        self._lut = np.ascontiguousarray(arr, dtype=np.uint8 if self.is_u8 else np.float32)
        self.ny, self.nx = int(self._lut.shape[0]), int(self._lut.shape[1])
        self.origin = np.asarray(origin, dtype=np.float64).ravel()[:2]
        self.res = float(res)
        self.inv_res = 1.0 / self.res
        self.max_depth = max(0, min(8, int(max_depth)))
        self.pad = 1 << self.max_depth
        self.nx_p = self.nx + 2 * self.pad
        self.ny_p = self.ny + 2 * self.pad
        self.oob_idx = self.nx_p * self.ny_p
        self.score_scale = float(score_scale) if score_scale is not None else (255.0 if self.is_u8 else 1.0)
        self._lib, self.backend = _resolve_lib(backend)
        self._ptr = None
        self._levels_np = None

        if self._lib is not None:
            self._ptr = self._lib.drone_csm_map_create(
                self._lut.ctypes.data,
                1 if self.is_u8 else 0,
                float(self.score_scale),
                self.nx, self.ny,
                float(self.origin[0]), float(self.origin[1]), float(self.res),
                self.max_depth,
            )
            if not self._ptr:
                self._lib = None
                self.backend = "numpy"
        if self._ptr is None:
            levels, pad, nx_p, ny_p, oob = _build_pyramids_numpy(self._lut, self.max_depth)
            self._levels_np = levels
            self.pad, self.nx_p, self.ny_p, self.oob_idx = pad, nx_p, ny_p, oob

    def close(self):
        if self._ptr is not None and self._lib is not None:
            self._lib.drone_csm_map_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def csm_search_grid(lut, origin, res, scan_xy, center, xs, ys, yaws,
                    topk=0, nms_xy=0.45, nms_yaw_deg=15.0,
                    map_handle=None, backend=None):
    """Dense 3-DOF correlative scan matcher matching scan_loc._search_vol flattening.

    Returns `(vol_f32 [len(yaws), len(xs)*len(ys)], topk_list)` where `topk_list` is a
    list of `(score, x, y, yaw)` tuples (sorted descending).
    Flattening: `dx = cx + repeat(xs, len(ys))`, `dy = cy + tile(ys, len(xs))`, `angs = wrap(cyaw + yaws)`.
    """
    L = np.ascontiguousarray(scan_xy, dtype=np.float32)
    if L.ndim != 2 or L.shape[1] < 2 or L.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32), []
    L = np.ascontiguousarray(L[:, :2], dtype=np.float32)
    xs_a = np.ascontiguousarray(xs, dtype=np.float32).ravel()
    ys_a = np.ascontiguousarray(ys, dtype=np.float32).ravel()
    yaws_a = np.ascontiguousarray(yaws, dtype=np.float32).ravel()
    nx_g, ny_g, na_g = int(xs_a.size), int(ys_a.size), int(yaws_a.size)
    if nx_g == 0 or ny_g == 0 or na_g == 0:
        return np.zeros((0, 0), dtype=np.float32), []

    cx, cy, cyaw = float(center[0]), float(center[1]), float(center[2])
    owned = False
    mh = map_handle
    if mh is None:
        mh = CsmMapHandle(lut, origin, res, max_depth=0, backend=backend)
        owned = True
    try:
        M = nx_g * ny_g
        vol = np.empty((na_g, M), dtype=np.float32)
        if mh._ptr is not None and mh._lib is not None:
            best = _DroneCsmPose()
            want_k = max(0, int(topk))
            topk_arr = (_DroneCsmPose * max(1, want_k))()
            n_out = ctypes.c_int(0)
            rc = mh._lib.drone_csm_search_grid(
                mh._ptr,
                L.ctypes.data_as(_C_F32_P), int(L.shape[0]),
                cx, cy, cyaw,
                xs_a.ctypes.data_as(_C_F32_P), nx_g,
                ys_a.ctypes.data_as(_C_F32_P), ny_g,
                yaws_a.ctypes.data_as(_C_F32_P), na_g,
                vol.ctypes.data_as(_C_F32_P),
                ctypes.byref(best),
                topk_arr if want_k > 0 else None,
                want_k, ctypes.byref(n_out),
                float(nms_xy), math.radians(float(nms_yaw_deg)),
            )
            if rc == 0:
                tk = [(float(topk_arr[i].score), float(topk_arr[i].x),
                       float(topk_arr[i].y), float(topk_arr[i].yaw))
                      for i in range(int(n_out.value))]
                return vol, tk

        # Pure-NumPy exact fallback (matching scan_loc._search_vol integer-aligned & float paths)
        lut_f = mh._lut.astype(np.float32, copy=False)
        fin = np.isfinite(L[:, 0]) & np.isfinite(L[:, 1])
        Lv = L[fin]
        ox, oy = float(mh.origin[0]), float(mh.origin[1])
        inv_res = np.float32(mh.inv_res)
        xs_f = xs_a.astype(np.float64)
        ys_f = ys_a.astype(np.float64)
        dx = (cx + np.repeat(xs_f, ny_g)).astype(np.float32)
        dy = (cy + np.tile(ys_f, nx_g)).astype(np.float32)
        angs = ((cyaw + yaws_a.astype(np.float64) + math.pi) % (2.0 * math.pi)) - math.pi
        rx_f = xs_f * mh.inv_res
        ry_f = ys_f * mh.inv_res
        rx_i = np.rint(rx_f).astype(np.int32)
        ry_i = np.rint(ry_f).astype(np.int32)
        int_aligned = (float(np.max(np.abs(rx_f - rx_i))) < 1e-3
                       and float(np.max(np.abs(ry_f - ry_i))) < 1e-3)
        if int_aligned:
            dx_c = np.repeat(rx_i, ny_g)
            dy_c = np.tile(ry_i, nx_g)
            for ia in range(na_g):
                c, s = np.float32(math.cos(float(angs[ia]))), np.float32(math.sin(float(angs[ia])))
                wx = c * Lv[:, 0] - s * Lv[:, 1] + np.float32(cx - ox)
                wy = s * Lv[:, 0] + c * Lv[:, 1] + np.float32(cy - oy)
                ix0 = np.floor(wx * inv_res).astype(np.int32)
                iy0 = np.floor(wy * inv_res).astype(np.int32)
                gx = dx_c[:, None] + ix0[None, :]
                gy = dy_c[:, None] + iy0[None, :]
                ok = (gx >= 0) & (gx < mh.nx) & (gy >= 0) & (gy < mh.ny)
                vol[ia] = np.where(ok, lut_f[np.where(ok, gy, 0), np.where(ok, gx, 0)], np.float32(0.0)).sum(axis=1)
        else:
            for ia in range(na_g):
                c, s = np.float32(math.cos(float(angs[ia]))), np.float32(math.sin(float(angs[ia])))
                w0x = c * Lv[:, 0] - s * Lv[:, 1]
                w0y = s * Lv[:, 0] + c * Lv[:, 1]
                fx = np.floor((dx[:, None] + w0x[None, :] - np.float32(ox)) * inv_res)
                fy = np.floor((dy[:, None] + w0y[None, :] - np.float32(oy)) * inv_res)
                ok = (fx >= 0) & (fx < mh.nx) & (fy >= 0) & (fy < mh.ny)
                ixc = np.where(ok, fx, 0).astype(np.int32)
                iyc = np.where(ok, fy, 0).astype(np.int32)
                vol[ia] = np.where(ok, lut_f[iyc, ixc], np.float32(0.0)).sum(axis=1)
        tk = []
        if topk > 0 and vol.size > 0:
            cands = []
            for ia in range(na_g):
                k = int(np.argmax(vol[ia]))
                cands.append((float(vol[ia, k]), float(dx[k]), float(dy[k]), float(angs[ia])))
            cands.sort(key=lambda c: c[0], reverse=True)
            nms_yaw_r = math.radians(float(nms_yaw_deg))
            for sc, px, py, pa in cands:
                if len(tk) >= int(topk):
                    break
                if all(abs(px - tx) >= nms_xy or abs(py - ty) >= nms_xy or
                       abs(((pa - ta + math.pi) % (2.0 * math.pi)) - math.pi) >= nms_yaw_r
                       for _, tx, ty, ta in tk):
                    tk.append((sc, px, py, pa))
        return vol, tk
    finally:
        if owned:
            mh.close()


def csm_bnb_score_nodes(handle, level_h, ix_pts, iy_pts, ia_arr, bx_arr, by_arr):
    """Exact BnB frontier scorer matching scan_loc._bnb_score_nodes (float32 or int64 for u8)."""
    ixp = np.ascontiguousarray(ix_pts, dtype=np.int32)
    iyp = np.ascontiguousarray(iy_pts, dtype=np.int32)
    ia = np.ascontiguousarray(ia_arr, dtype=np.int32).ravel()
    bx = np.ascontiguousarray(bx_arr, dtype=np.int32).ravel()
    by = np.ascontiguousarray(by_arr, dtype=np.int32).ravel()
    n_nodes = int(ia.size)
    if n_nodes == 0:
        return np.zeros(0, dtype=np.int64 if handle.is_u8 else np.float32)

    if handle._ptr is not None and handle._lib is not None:
        out = np.empty(n_nodes, dtype=np.float32)
        rc = handle._lib.drone_csm_bnb_score_nodes(
            handle._ptr, int(level_h),
            ixp.ctypes.data_as(_C_I32_P), iyp.ctypes.data_as(_C_I32_P),
            int(ixp.shape[0]), int(ixp.shape[1]),
            ia.ctypes.data_as(_C_I32_P), bx.ctypes.data_as(_C_I32_P), by.ctypes.data_as(_C_I32_P),
            n_nodes, out.ctypes.data_as(_C_F32_P),
        )
        if rc == 0:
            return np.rint(out).astype(np.int64) if handle.is_u8 else out

    # Pure-NumPy fallback
    if handle._levels_np is None:
        levels, _, _, _, _ = _build_pyramids_numpy(handle._lut, handle.max_depth)
        handle._levels_np = levels
    px = ixp[ia] + bx[:, None]
    py = iyp[ia] + by[:, None]
    ok = (px >= 0) & (px < handle.nx_p) & (py >= 0) & (py < handle.ny_p)
    flat_idx = np.where(ok, py * handle.nx_p + px, handle.oob_idx)
    vals = handle._levels_np[int(level_h)][flat_idx]
    if handle.is_u8:
        return vals.sum(axis=1, dtype=np.int64)
    return vals.sum(axis=1).astype(np.float32)


def csm_bnb_search(handle, scan_xy, prior, xy=2.4, yaw_deg=180.0, ang_step_deg=None,
                   h_leaf=1, h_root=None, min_score_frac=0.35, k_probe=16,
                   return_topk=0, topk_margin=0.88, nms_xy=0.45, nms_yaw_deg=15.0):
    """Full multi-level BnB 2D correlative scan matcher matching scan_loc.bnb_search_batched()."""
    t0 = time.time()
    L = np.ascontiguousarray(scan_xy, dtype=np.float32)
    if L.ndim != 2 or L.shape[1] < 2 or L.shape[0] == 0:
        return None
    L = np.ascontiguousarray(L[:, :2], dtype=np.float32)
    if handle._ptr is not None and handle._lib is not None:
        best = _DroneCsmPose()
        matched = ctypes.c_int(0)
        nodes_eval = ctypes.c_int(0)
        total_leaf = ctypes.c_int(0)
        n_ang = ctypes.c_int(0)
        want_k = max(0, int(return_topk))
        tk_arr = (_DroneCsmPose * max(1, want_k))()
        n_tk = ctypes.c_int(0)
        rc = handle._lib.drone_csm_bnb_search(
            handle._ptr,
            L.ctypes.data_as(_C_F32_P), int(L.shape[0]),
            float(prior[0]), float(prior[1]), float(prior[2]),
            float(xy), float(yaw_deg),
            float(ang_step_deg) if ang_step_deg is not None else -1.0,
            int(h_leaf), int(h_root) if h_root is not None else -1,
            float(min_score_frac), int(k_probe),
            ctypes.byref(best), ctypes.byref(matched),
            ctypes.byref(nodes_eval), ctypes.byref(total_leaf), ctypes.byref(n_ang),
            tk_arr if want_k > 0 else None, want_k, ctypes.byref(n_tk),
            float(topk_margin), float(nms_xy), float(nms_yaw_deg),
        )
        if rc == 0:
            elapsed_ms = (time.time() - t0) * 1e3
            out = {
                "pose": np.array([best.x, best.y, best.yaw], dtype=np.float64),
                "score": float(best.score),
                "matched": bool(matched.value),
                "ms": elapsed_ms,
                "nodes_eval": int(nodes_eval.value),
                "total_leaf_grid": int(total_leaf.value),
                "prune_pct": 100.0 * (1.0 - float(nodes_eval.value) / max(float(total_leaf.value), 1.0)),
                "n_angles": int(n_ang.value),
            }
            if want_k > 0:
                out["topk_poses"] = [(float(tk_arr[i].x), float(tk_arr[i].y), float(tk_arr[i].yaw))
                                     for i in range(int(n_tk.value))]
            return out

    # Pure-NumPy fallback using csm_bnb_score_nodes
    fin = np.isfinite(L[:, 0]) & np.isfinite(L[:, 1])
    Lv = L[fin].astype(np.float64)
    n_pts = len(Lv)
    if n_pts == 0:
        return None
    hl = max(0, min(int(h_leaf), handle.max_depth))
    leaf_res = float(1 << hl) * handle.res
    if ang_step_deg is None:
        d_max = min(8.0, max(1.5, float(np.hypot(Lv[:, 0], Lv[:, 1]).max())))
        cos_v = max(-1.0, min(1.0, 1.0 - (leaf_res * leaf_res) / (2.0 * d_max * d_max)))
        ang_step_rad = max(math.radians(1.0), min(math.radians(6.0), math.acos(cos_v)))
    else:
        ang_step_rad = max(math.radians(float(ang_step_deg)), math.radians(0.25))
    y_rad = math.radians(float(yaw_deg))
    if yaw_deg >= 179.9:
        n_a = max(1, int(round(2.0 * math.pi / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-math.pi, math.pi, n_a, endpoint=False)
    elif yaw_deg <= 1e-6:
        angs = np.array([float(prior[2])], dtype=np.float64)
    else:
        nh = max(1, int(math.ceil(y_rad / ang_step_rad)))
        angs = float(prior[2]) + np.linspace(-nh * ang_step_rad, nh * ang_step_rad, 2 * nh + 1)
    ca, sa = np.cos(angs)[:, None], np.sin(angs)[:, None]
    ix_pts = np.floor((ca * Lv[:, 0][None, :] - sa * Lv[:, 1][None, :]) * handle.inv_res).astype(np.int32)
    iy_pts = np.floor((sa * Lv[:, 0][None, :] + ca * Lv[:, 1][None, :]) * handle.inv_res).astype(np.int32)
    cx0 = int(math.floor((float(prior[0]) - handle.origin[0]) * handle.inv_res)) + handle.pad
    cy0 = int(math.floor((float(prior[1]) - handle.origin[1]) * handle.inv_res)) + handle.pad
    rad_cells = int(math.ceil(float(xy) * handle.inv_res))
    H = handle.max_depth if h_root is None else max(hl, min(int(h_root), handle.max_depth))
    if rad_cells < (1 << hl):
        H = hl
    step_H = 1 << H
    xs_r = np.arange(cx0 - rad_cells, cx0 + rad_cells + 1, step_H, dtype=np.int32)
    ys_r = np.arange(cy0 - rad_cells, cy0 + rad_cells + 1, step_H, dtype=np.int32)
    bx_g, by_g = np.meshgrid(xs_r, ys_r, indexing="xy")
    bx_1, by_1 = bx_g.ravel(), by_g.ravel()
    n_a = len(angs)
    ia_f = np.repeat(np.arange(n_a, dtype=np.int32), len(bx_1))
    bx_f = np.tile(bx_1, n_a)
    by_f = np.tile(by_1, n_a)
    total_leaf = int(n_a * (len(xs_r) * (step_H // (1 << hl))) * (len(ys_r) * (step_H // (1 << hl))))
    floor_score = max(0.0, float(min_score_frac)) * handle.score_scale * float(n_pts)
    best_score = floor_score
    prune_eps = 1e-5 * handle.score_scale
    best_node = None
    leaf_scores = None
    leaf_ia = leaf_bx = leaf_by = None
    want_topk = max(0, int(return_topk))
    nodes_eval = 0
    for h in range(H, hl - 1, -1):
        if len(ia_f) == 0:
            break
        scores = csm_bnb_score_nodes(handle, h, ix_pts, iy_pts, ia_f, bx_f, by_f)
        nodes_eval += len(ia_f)
        if h == hl:
            im = int(np.argmax(scores))
            if float(scores[im]) >= best_score:
                best_score = float(scores[im])
                best_node = (int(ia_f[im]), int(bx_f[im]), int(by_f[im]))
            if want_topk > 0:
                leaf_scores = scores
                leaf_ia, leaf_bx, leaf_by = ia_f, bx_f, by_f
            break
        kp = min(int(k_probe), len(scores))
        if kp > 0:
            top_k = np.argpartition(scores, -kp)[-kp:] if kp < len(scores) else np.arange(len(scores))
            mid_off = max(0, (1 << (h - 1)) - (1 << hl))
            sc_lb = csm_bnb_score_nodes(handle, hl, ix_pts, iy_pts, ia_f[top_k], bx_f[top_k] + mid_off, by_f[top_k] + mid_off)
            nodes_eval += len(top_k)
            j = int(np.argmax(sc_lb))
            if float(sc_lb[j]) > best_score:
                best_score = float(sc_lb[j])
                tk = int(top_k[j])
                best_node = (int(ia_f[tk]), int(bx_f[tk] + mid_off), int(by_f[tk] + mid_off))
        prune_thr = (max(floor_score, best_score * float(topk_margin)) if want_topk > 1 else best_score) - prune_eps
        keep = scores >= prune_thr
        if not np.any(keep):
            ia_f = ia_f[:0]
            break
        ia_k, bx_k, by_k = ia_f[keep], bx_f[keep], by_f[keep]
        if want_topk > 1 and len(ia_k) > 4096:
            sc_k = scores[keep]
            cap_i = np.argpartition(sc_k, -4096)[-4096:]
            ia_k, bx_k, by_k = ia_k[cap_i], bx_k[cap_i], by_k[cap_i]
        half = 1 << (h - 1)
        ia_f = np.concatenate([ia_k, ia_k, ia_k, ia_k])
        bx_f = np.concatenate([bx_k, bx_k + half, bx_k, bx_k + half])
        by_f = np.concatenate([by_k, by_k, by_k + half, by_k + half])
    elapsed_ms = (time.time() - t0) * 1e3
    if best_node is None:
        out = {"pose": np.array(prior, dtype=np.float64), "score": 0.0, "matched": False,
               "ms": elapsed_ms, "nodes_eval": nodes_eval, "total_leaf_grid": total_leaf,
               "prune_pct": 100.0 * (1.0 - float(nodes_eval) / max(float(total_leaf), 1.0)), "n_angles": n_a}
        if want_topk > 0:
            out["topk_poses"] = []
        return out
    half_leaf = 0.5 * float(1 << hl)
    wx = handle.origin[0] + (float(best_node[1] - handle.pad) + half_leaf) * handle.res
    wy = handle.origin[1] + (float(best_node[2] - handle.pad) + half_leaf) * handle.res
    wyaw = ((float(angs[best_node[0]]) + math.pi) % (2.0 * math.pi)) - math.pi
    out = {"pose": np.array([wx, wy, wyaw], dtype=np.float64),
           "score": float(best_score) / (handle.score_scale * float(n_pts)),
           "matched": True, "ms": elapsed_ms, "nodes_eval": nodes_eval,
           "total_leaf_grid": total_leaf,
           "prune_pct": 100.0 * (1.0 - float(nodes_eval) / max(float(total_leaf), 1.0)), "n_angles": n_a}
    if want_topk > 0:
        picked = [(float(wx), float(wy), float(wyaw))]
        if leaf_scores is not None and len(leaf_scores) > 0 and want_topk > 1:
            nms_yaw_rad = math.radians(float(nms_yaw_deg))
            c_idx = np.nonzero(leaf_scores >= max(floor_score, best_score * float(topk_margin)))[0]
            if len(c_idx) > 256:
                c_idx = c_idx[np.argpartition(leaf_scores[c_idx], -256)[-256:]]
            order = c_idx[np.argsort(leaf_scores[c_idx])[::-1]]
            for idx_i in order:
                if len(picked) >= want_topk:
                    break
                cx_ = handle.origin[0] + (float(int(leaf_bx[idx_i]) - handle.pad) + half_leaf) * handle.res
                cy_ = handle.origin[1] + (float(int(leaf_by[idx_i]) - handle.pad) + half_leaf) * handle.res
                ca_ = ((float(angs[int(leaf_ia[idx_i])]) + math.pi) % (2.0 * math.pi)) - math.pi
                if all(abs(cx_ - px_) >= float(nms_xy) or abs(cy_ - py_) >= float(nms_xy) or
                       abs(((ca_ - pa_ + math.pi) % (2.0 * math.pi)) - math.pi) >= nms_yaw_rad
                       for px_, py_, pa_ in picked):
                    picked.append((float(cx_), float(cy_), float(ca_)))
        out["topk_poses"] = picked
    return out


# ---------------------------------------------------------------------------
# Kernel C: Fused D430 Depth -> 3D Obstacle Bins + Virtual 2D LiDAR Slice
# ---------------------------------------------------------------------------

def _make_depth_cfg(fx, fy, cx, cy, calib_w, calib_h, step, inc_deg, n_bins, off_deg,
                    rmin, rmax, rmax_clear, above, floor_margin, floor_slope,
                    mount_pitch_deg, cam_dx, cam_dz, scale, kth, min_pts,
                    fly_grad_mm, fly_rel_frac, fly_min_nbrs, ir_sat_thr):
    cfg = _DroneDepthConfig()
    cfg.fx = float(fx)
    cfg.fy = float(fy)
    cfg.cx = float(cx)
    cfg.cy = float(cy)
    cfg.calib_w = int(calib_w)
    cfg.calib_h = int(calib_h)
    cfg.step = int(step)
    cfg.inc_deg = float(inc_deg)
    cfg.n_bins = int(n_bins)
    cfg.off_deg = float(off_deg)
    cfg.rmin = float(rmin)
    cfg.rmax = float(rmax)
    cfg.rmax_clear = float(rmax_clear)
    cfg.above = float(above)
    cfg.floor_margin = float(floor_margin)
    cfg.floor_slope = float(floor_slope)
    cfg.mount_pitch_rad = math.radians(float(mount_pitch_deg))
    cfg.cam_dx = float(cam_dx)
    cfg.cam_dz = float(cam_dz)
    cfg.scale = float(scale)
    cfg.kth = int(kth)
    cfg.min_pts = int(min_pts)
    cfg.fly_grad_mm = int(fly_grad_mm)
    cfg.fly_rel_frac = float(fly_rel_frac)
    cfg.fly_min_nbrs = int(fly_min_nbrs)
    cfg.ir_sat_thr = int(ir_sat_thr)
    return cfg


def depth_obstacles(depth_u16, roll=0.0, pitch=0.0, hagl=1.0,
                    fx=385.0, fy=385.0, cx=320.0, cy=240.0, calib_w=640, calib_h=480,
                    step=4, inc_deg=2.0, n_bins=None, off_deg=None,
                    rmin=0.35, rmax=6.0, rmax_clear=None, above=0.5, floor_margin=0.25,
                    floor_slope=0.025, mount_pitch_deg=0.0, cam_dx=0.0, cam_dz=0.0,
                    scale=0.001, kth=10, min_pts=12,
                    fly_grad_mm=0, fly_rel_frac=0.0, fly_min_nbrs=0,
                    ir_u8=None, ir_sat_thr=0, backend=None):
    """Fused 3D depth -> 72 uint16 obstacle bins (cm) + optional flying-pixel/IR-sat filter.

    Returns `(dist72_u16, filtered_fly_count)`.
    """
    if depth_u16 is None or depth_u16.size == 0 or depth_u16.ndim != 2:
        return np.full(72, _UNKNOWN, dtype=np.uint16), 0
    if not (math.isfinite(roll) and math.isfinite(pitch) and math.isfinite(hagl)) or hagl < 0.0:
        return np.full(72, _UNKNOWN, dtype=np.uint16), 0

    hfov = 2.0 * math.degrees(math.atan(max(cx, calib_w - cx) / fx))
    nb = min(72, int(hfov // inc_deg)) if n_bins is None else int(n_bins)
    off = (-nb * inc_deg / 2.0 + inc_deg / 2.0) if off_deg is None else float(off_deg)
    rc_m = max(rmax * 2.0, rmax + 4.0) if rmax_clear is None else float(rmax_clear)

    lib, _ = _resolve_lib(backend)
    if lib is not None and depth_u16.dtype == np.uint16:
        d_c = np.ascontiguousarray(depth_u16, dtype=np.uint16)
        ir_c = np.ascontiguousarray(ir_u8, dtype=np.uint8) if (ir_u8 is not None and ir_u8.shape == d_c.shape) else None
        h, w = d_c.shape
        cfg = _make_depth_cfg(
            fx, fy, cx, cy, calib_w, calib_h, step, inc_deg, nb, off,
            rmin, rmax, rc_m, above, floor_margin, floor_slope,
            mount_pitch_deg, cam_dx, cam_dz, scale, kth, min_pts,
            fly_grad_mm, fly_rel_frac, fly_min_nbrs, ir_sat_thr if ir_c is not None else 0,
        )
        out = np.full(72, _UNKNOWN, dtype=np.uint16)
        n_fly = ctypes.c_int32(0)
        rc = lib.drone_depth_obstacles_u16(
            d_c.ctypes.data_as(_C_U16_P),
            ir_c.ctypes.data_as(_C_U8_P) if ir_c is not None else None,
            w, h, float(roll), float(pitch), float(hagl),
            ctypes.byref(cfg),
            out.ctypes.data_as(_C_U16_P), ctypes.byref(n_fly),
        )
        if rc == 0:
            return out, int(n_fly.value)

    # Pure-NumPy fallback (exact parity with depth_cpu.cpp & depth_cuda.cu:
    # count both IR-sat and flying-pixel rejections strictly AFTER height-band filter in_z)
    h_in, w_in = depth_u16.shape
    sub = depth_u16[::step, ::step]
    z = sub.astype(np.float32)
    valid = (sub > 0) if sub.dtype == np.uint16 else (np.isfinite(z) & (z > 0.0))

    sx = float(w_in) / float(calib_w)
    sy = float(h_in) / float(calib_h)
    u = np.arange(0, w_in, step, dtype=np.float32)
    v = np.arange(0, h_in, step, dtype=np.float32)
    rb_x = (u - np.float32(cx * sx)) / np.float32(fx * sx)
    db0_y = (v - np.float32(cy * sy)) / np.float32(fy * sy)
    mp = math.radians(float(mount_pitch_deg))
    if mp:
        cq, sq = math.cos(mp), math.sin(mp)
        fb_y = (cq - sq * db0_y).astype(np.float32)
        db_y = (sq + cq * db0_y).astype(np.float32)
    else:
        fb_y = np.ones_like(db0_y, dtype=np.float32)
        db_y = db0_y
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    sc32 = np.float32(scale)
    dl_y = (np.float32(-sp) * fb_y + np.float32(cp * cr) * db_y) * sc32
    d_l = z * (dl_y[:, None] + (np.float32(cp * sr) * sc32 * rb_x)[None, :])
    h_cam = (hagl + sp * cam_dx + cp * cr * cam_dz) if cam_dx else (hagl + cam_dz)
    h_lim = np.float32(h_cam - floor_margin)
    in_z = valid & (d_l > np.float32(-above)) & (d_l < h_lim)

    n_fly_i = 0
    if ir_u8 is not None and ir_sat_thr > 0 and ir_u8.shape == depth_u16.shape:
        sat_m = ir_u8[::step, ::step] >= int(ir_sat_thr)
        n_fly_i += int(np.count_nonzero(in_z & sat_m))
        in_z = in_z & (~sat_m)
    if fly_min_nbrs > 0 and (fly_grad_mm > 0 or fly_rel_frac > 0.0) and sub.dtype == np.uint16:
        zi = sub.astype(np.int32)
        thr = np.maximum(float(fly_grad_mm), float(fly_rel_frac) * z).astype(np.int32)
        agree = np.zeros(zi.shape, dtype=np.int32)
        agree[:, 1:] += ((zi[:, :-1] > 0) & (np.abs(zi[:, 1:] - zi[:, :-1]) <= thr[:, 1:]))
        agree[:, :-1] += ((zi[:, 1:] > 0) & (np.abs(zi[:, :-1] - zi[:, 1:]) <= thr[:, :-1]))
        agree[1:, :] += ((zi[:-1, :] > 0) & (np.abs(zi[1:, :] - zi[:-1, :]) <= thr[1:, :]))
        agree[:-1, :] += ((zi[1:, :] > 0) & (np.abs(zi[:-1, :] - zi[1:, :]) <= thr[:-1, :]))
        fly = in_z & (agree < int(fly_min_nbrs))
        n_fly_i += int(np.count_nonzero(fly))
        in_z = in_z & (~fly)

    vy, vx = np.nonzero(in_z)
    out = np.full(72, _UNKNOWN, dtype=np.uint16)
    if not vy.size:
        return out, n_fly_i
    zv = z[vy, vx] * sc32
    u_fl = (np.float32(cp) * fb_y + np.float32(sp * cr) * db_y)[vy] + np.float32(sp * sr) * rb_x[vx]
    u_r1 = np.float32(cr) * rb_x[vx] - np.float32(sr) * db_y[vy]
    rng = zv * np.hypot(u_fl, u_r1)
    if floor_slope > 0.0:
        keep = d_l[vy, vx] < (h_lim - np.float32(floor_slope) * rng)
        if not keep.any():
            return out, n_fly_i
        u_fl, u_r1, rng = u_fl[keep], u_r1[keep], rng[keep]
    b_all = np.floor(np.arctan2(u_r1, u_fl) * np.float32(180.0 / (math.pi * inc_deg)) +
                     np.float32(0.5 - off / inc_deg)).astype(np.int32)
    in_fov = (b_all >= 0) & (b_all < nb)
    bg, rg = b_all[in_fov], rng[in_fov]
    if not bg.size:
        return out, n_fly_i
    rmax_cm = int(rmax * 100.0)
    n_conf = np.bincount(bg[(rg > rmin) & (rg < rc_m)], minlength=nb)
    cnt_guard = np.bincount(bg[rg < rmax], minlength=nb)
    out[:nb][(n_conf >= min_pts) & (cnt_guard < 1)] = rmax_cm + 1
    obs_m = (rg > rmin) & (rg < rmax)
    bn, rn = bg[obs_m], rg[obs_m]
    if bn.size:
        cnt = np.bincount(bn, minlength=nb)
        ok = cnt >= min(kth, min_pts)
        if ok.any():
            stride = rmax_cm + 1
            cm = np.clip(rn * np.float32(100.0), np.float32(0.0), np.float32(rmax_cm)).astype(np.int32)
            hist = np.bincount(bn * stride + cm, minlength=nb * stride).reshape(nb, stride)
            cs = np.cumsum(hist[ok], axis=1)
            target = np.minimum(kth, cnt[ok])[:, None]
            out[:nb][ok] = np.argmax(cs >= target, axis=1).astype(np.uint16)
    return out, n_fly_i


def depth_virtual_lidar(depth_u16, roll=0.0, pitch=0.0, hagl=1.0,
                        fx=385.0, fy=385.0, cx=320.0, cy=240.0, calib_w=640, calib_h=480,
                        mount_pitch_deg=8.6, cam_dx=0.0, cam_dz=0.06,
                        z_band=(-0.35, 0.35), lidar_z=0.17, floor_margin=0.25, floor_slope=0.025,
                        rmin=0.35, rmax=5.5, n_rays=79, min_pts=8, step=4, scale=0.001,
                        fly_grad_mm=250, fly_rel_frac=0.12, fly_min_nbrs=2,
                        ir_u8=None, ir_sat_thr=250, backend=None):
    """Extract levelled Virtual 2D LiDAR slice from D430 depth in yaw-only body FLU frame.

    Returns `(pts_xy_f32 [K, 2], ranges_f32 [K], angles_f32 [K])` where:
      - `pts_xy`: (K, 2) float32 in body FLU (x forward, y left, `cam_dx` applied)
      - `ranges`: (K,) float32 horizontal range (m)
      - `angles`: (K,) float32 REP-103 CCW azimuth angle (rad, 0 = forward, +left)
    Ready to concatenate with `scan_loc.level_scan()` when S2 Pro has sparse hits (< 20 pts).
    """
    empty = (np.zeros((0, 2), dtype=np.float32),
             np.zeros(0, dtype=np.float32),
             np.zeros(0, dtype=np.float32))
    if depth_u16 is None or depth_u16.size == 0 or depth_u16.ndim != 2:
        return empty
    if not (math.isfinite(roll) and math.isfinite(pitch) and math.isfinite(hagl)) or hagl < 0.0:
        return empty

    n_rays_i = max(1, int(n_rays))
    z_lo, z_hi = float(z_band[0]), float(z_band[1])
    lib, _ = _resolve_lib(backend)
    if lib is not None and depth_u16.dtype == np.uint16:
        d_c = np.ascontiguousarray(depth_u16, dtype=np.uint16)
        ir_c = np.ascontiguousarray(ir_u8, dtype=np.uint8) if (ir_u8 is not None and ir_u8.shape == d_c.shape) else None
        h, w = d_c.shape
        cfg = _make_depth_cfg(
            fx, fy, cx, cy, calib_w, calib_h, step, 2.0, 40, -39.0,
            rmin, rmax, max(rmax * 2.0, rmax + 4.0), 0.5, floor_margin, floor_slope,
            mount_pitch_deg, cam_dx, cam_dz, scale, 10, min_pts,
            fly_grad_mm, fly_rel_frac, fly_min_nbrs, ir_sat_thr if ir_c is not None else 0,
        )
        out_xy = np.empty((n_rays_i, 2), dtype=np.float32)
        out_r = np.empty(n_rays_i, dtype=np.float32)
        out_a = np.empty(n_rays_i, dtype=np.float32)
        n_valid = ctypes.c_int(0)
        rc = lib.drone_depth_virtual_lidar_u16(
            d_c.ctypes.data_as(_C_U16_P),
            ir_c.ctypes.data_as(_C_U8_P) if ir_c is not None else None,
            w, h, float(roll), float(pitch), float(hagl),
            ctypes.byref(cfg),
            float(lidar_z), z_lo, z_hi,
            n_rays_i, int(min_pts),
            out_xy.ctypes.data_as(_C_F32_P),
            out_r.ctypes.data_as(_C_F32_P),
            out_a.ctypes.data_as(_C_F32_P),
            n_rays_i, ctypes.byref(n_valid),
        )
        if rc == 0:
            k = int(n_valid.value)
            return out_xy[:k].copy(), out_r[:k].copy(), out_a[:k].copy()

    # Pure-NumPy fallback
    h_in, w_in = depth_u16.shape
    sub = depth_u16[::step, ::step]
    z = sub.astype(np.float32)
    valid = (sub > 0) if sub.dtype == np.uint16 else (np.isfinite(z) & (z > 0.0))
    if ir_u8 is not None and ir_sat_thr > 0 and ir_u8.shape == depth_u16.shape:
        valid = valid & (ir_u8[::step, ::step] < int(ir_sat_thr))
    if fly_min_nbrs > 0 and (fly_grad_mm > 0 or fly_rel_frac > 0.0) and sub.dtype == np.uint16:
        zi = sub.astype(np.int32)
        thr = np.maximum(float(fly_grad_mm), float(fly_rel_frac) * z).astype(np.int32)
        agree = np.zeros(zi.shape, dtype=np.int32)
        agree[:, 1:] += ((zi[:, :-1] > 0) & (np.abs(zi[:, 1:] - zi[:, :-1]) <= thr[:, 1:]))
        agree[:, :-1] += ((zi[:, 1:] > 0) & (np.abs(zi[:, :-1] - zi[:, 1:]) <= thr[:, :-1]))
        agree[1:, :] += ((zi[:-1, :] > 0) & (np.abs(zi[1:, :] - zi[:-1, :]) <= thr[1:, :]))
        agree[:-1, :] += ((zi[1:, :] > 0) & (np.abs(zi[:-1, :] - zi[1:, :]) <= thr[:-1, :]))
        valid = valid & (agree >= int(fly_min_nbrs))

    sx = float(w_in) / float(calib_w)
    sy = float(h_in) / float(calib_h)
    fx_s, fy_s = float(fx) * sx, float(fy) * sy
    cx_s, cy_s = float(cx) * sx, float(cy) * sy
    u = np.arange(0, w_in, step, dtype=np.float32)
    v = np.arange(0, h_in, step, dtype=np.float32)
    rb_x = (u - np.float32(cx_s)) / np.float32(fx_s)
    db0_y = (v - np.float32(cy_s)) / np.float32(fy_s)
    mp = math.radians(float(mount_pitch_deg))
    if mp:
        cq, sq = math.cos(mp), math.sin(mp)
        fb_y = (cq - sq * db0_y).astype(np.float32)
        db_y = (sq + cq * db0_y).astype(np.float32)
    else:
        fb_y = np.ones_like(db0_y, dtype=np.float32)
        db_y = db0_y
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    sc32 = np.float32(scale)
    h_cam = (hagl + sp * cam_dx + cp * cr * cam_dz) if cam_dx else (hagl + cam_dz)
    h_lidar = hagl + float(lidar_z)
    d_l = z * (((np.float32(-sp) * fb_y + np.float32(cp * cr) * db_y) * sc32)[:, None] +
               (np.float32(cp * sr) * sc32 * rb_x)[None, :])
    z_floor = np.float32(h_cam) - d_l
    z_rel = z_floor - np.float32(h_lidar)
    keep_m = valid & (z_rel >= np.float32(z_lo)) & (z_rel <= np.float32(z_hi)) & (z_floor > np.float32(floor_margin))
    vy, vx = np.nonzero(keep_m)
    if not vy.size:
        return empty
    zv = z[vy, vx] * sc32
    x_flu = zv * ((np.float32(cp) * fb_y + np.float32(sp * cr) * db_y)[vy] + np.float32(sp * sr) * rb_x[vx]) + np.float32(cp * cam_dx)
    y_flu = -zv * (np.float32(cr) * rb_x[vx] - np.float32(sr) * db_y[vy])
    rng = np.hypot(x_flu, y_flu)
    ok = (rng > rmin) & (rng < rmax)
    if floor_slope > 0.0:
        ok = ok & (z_floor[vy, vx] > (np.float32(floor_margin) + np.float32(floor_slope) * rng))
    if not ok.any():
        return empty
    x_flu, y_flu, rng = x_flu[ok], y_flu[ok], rng[ok]
    ang = np.arctan2(y_flu, x_flu)
    hfov_rad = 2.0 * math.atan(max(cx_s, float(w_in) - cx_s) / fx_s)
    ang_min = -0.5 * hfov_rad
    d_ang = hfov_rad / float(n_rays_i)
    bins = np.floor((ang - ang_min) / d_ang).astype(np.int32)
    pts_xy, ranges_l, angles_l = [], [], []
    min_p = max(1, int(min_pts))
    for b in range(n_rays_i):
        rb = rng[bins == b]
        if rb.size < min_p:
            continue
        rb.sort()
        r_med = float(rb[min(rb.size - 1, int(0.35 * rb.size))])
        a_c = ang_min + (b + 0.5) * d_ang
        pts_xy.append((r_med * math.cos(a_c), r_med * math.sin(a_c)))
        ranges_l.append(r_med)
        angles_l.append(a_c)
    if not pts_xy:
        return empty
    return (np.asarray(pts_xy, dtype=np.float32),
            np.asarray(ranges_l, dtype=np.float32),
            np.asarray(angles_l, dtype=np.float32))


# ---------------------------------------------------------------------------
# Kernel D: Belly Optical Flow Hotspots
# ---------------------------------------------------------------------------

def belly_local_min_eig(img_u8, pts, blur3=False, backend=None):
    """Exact 5x5 Sobel Shi-Tomasi min-eigenvalue at candidate corners (belly_flow._local_min_eig)."""
    p = np.ascontiguousarray(pts, dtype=np.float32).reshape(-1, 2)
    n = p.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    img = np.ascontiguousarray(img_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    lib, _ = _resolve_lib(backend)
    if lib is not None:
        out = np.empty(n, dtype=np.float32)
        rc = lib.drone_belly_local_min_eig_u8(
            img.ctypes.data_as(_C_U8_P), w, h,
            p.ctypes.data_as(_C_F32_P), n, 1 if blur3 else 0,
            out.ctypes.data_as(_C_F32_P),
        )
        if rc == 0:
            return out

    # Pure-NumPy fallback
    eig_scale = 1.0 / ((4.0 * 255.0) ** 2 * 25.0)
    xi = np.clip(np.rint(p[:, 0]).astype(np.int32), 0, w - 1)
    yi = np.clip(np.rint(p[:, 1]).astype(np.int32), 0, h - 1)
    pad = 4 if blur3 else 3
    inb = (xi >= pad) & (xi < w - pad) & (yi >= pad) & (yi < h - pad)
    out = np.zeros(n, dtype=np.float32)
    if not inb.any():
        return out
    offs = np.arange(-pad, pad + 1, dtype=np.int32)
    dy, dx = np.meshgrid(offs, offs, indexing="ij")
    patches = img[yi[inb, None, None] + dy[None, :, :], xi[inb, None, None] + dx[None, :, :]].astype(np.float32)
    if blur3:
        patches = (patches[:, :-2, :] + 2.0 * patches[:, 1:-1, :] + patches[:, 2:, :]) * 0.25
        patches = (patches[:, :, :-2] + 2.0 * patches[:, :, 1:-1] + patches[:, :, 2:]) * 0.25
    gx = ((patches[:, :-2, 2:] + 2.0 * patches[:, 1:-1, 2:] + patches[:, 2:, 2:]) -
          (patches[:, :-2, :-2] + 2.0 * patches[:, 1:-1, :-2] + patches[:, 2:, :-2]))
    gy = ((patches[:, 2:, :-2] + 2.0 * patches[:, 2:, 1:-1] + patches[:, 2:, 2:]) -
          (patches[:, :-2, :-2] + 2.0 * patches[:, :-2, 1:-1] + patches[:, :-2, 2:]))
    sxx = (gx * gx).sum(axis=(1, 2))
    syy = (gy * gy).sum(axis=(1, 2))
    sxy = (gx * gy).sum(axis=(1, 2))
    tr = sxx + syy
    disc = np.sqrt(np.maximum(0.0, (sxx - syy) * (sxx - syy) + 4.0 * sxy * sxy))
    out[inb] = (0.5 * (tr - disc) * eig_scale).astype(np.float32)
    return out


def belly_patch_ncc(g0, g1, p0, p1, half=2, backend=None):
    """Exact (2*half+1)^2 zero-mean normalized cross-correlation (belly_flow._patch_ncc)."""
    p0_a = np.ascontiguousarray(p0, dtype=np.float32).reshape(-1, 2)
    p1_a = np.ascontiguousarray(p1, dtype=np.float32).reshape(-1, 2)
    n = p0_a.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    img0 = np.ascontiguousarray(g0, dtype=np.uint8)
    img1 = np.ascontiguousarray(g1, dtype=np.uint8)
    h, w = img0.shape[:2]
    lib, _ = _resolve_lib(backend)
    if lib is not None:
        out = np.empty(n, dtype=np.float32)
        rc = lib.drone_belly_patch_ncc_u8(
            img0.ctypes.data_as(_C_U8_P), img1.ctypes.data_as(_C_U8_P),
            w, h,
            p0_a.ctypes.data_as(_C_F32_P), p1_a.ctypes.data_as(_C_F32_P),
            n, int(half), out.ctypes.data_as(_C_F32_P),
        )
        if rc == 0:
            return out

    # Pure-NumPy fallback
    x0 = np.rint(p0_a[:, 0]).astype(np.int32)
    y0 = np.rint(p0_a[:, 1]).astype(np.int32)
    x1 = np.rint(p1_a[:, 0]).astype(np.int32)
    y1 = np.rint(p1_a[:, 1]).astype(np.int32)
    inb = ((x0 >= half) & (x0 < w - half) & (y0 >= half) & (y0 < h - half) &
           (x1 >= half) & (x1 < w - half) & (y1 >= half) & (y1 < h - half))
    ncc = np.zeros(n, dtype=np.float32)
    if not inb.any():
        return ncc
    offs = np.arange(-half, half + 1, dtype=np.int32)
    dy, dx = np.meshgrid(offs, offs, indexing="ij")
    dy, dx = dy.ravel()[None, :], dx.ravel()[None, :]
    P0 = img0[y0[inb, None] + dy, x0[inb, None] + dx].astype(np.float32)
    P1 = img1[y1[inb, None] + dy, x1[inb, None] + dx].astype(np.float32)
    P0 -= P0.mean(axis=1, keepdims=True)
    P1 -= P1.mean(axis=1, keepdims=True)
    denom = np.sqrt((P0 * P0).sum(axis=1) * (P1 * P1).sum(axis=1))
    valid = denom > 1e-6
    out = np.zeros(P0.shape[0], dtype=np.float32)
    if valid.any():
        out[valid] = (P0[valid] * P1[valid]).sum(axis=1) / denom[valid]
    ncc[inb] = out
    return ncc


def belly_specular_mask(g, base_mask, backend=None):
    """Fused 1/4-scale specular glare mask matching belly_flow.specular_mask()."""
    img = np.ascontiguousarray(g, dtype=np.uint8)
    bm = np.ascontiguousarray(base_mask, dtype=np.uint8)
    h, w = img.shape[:2]
    if h < 4 or w < 4:
        return base_mask, None, 0.0
    lib, _ = _resolve_lib(backend)
    if lib is not None and h >= 32 and w >= 32:
        out_m = np.empty((h, w), dtype=np.uint8)
        out_g = np.empty((h, w), dtype=np.uint8)
        spec_f = ctypes.c_float(0.0)
        has_g = ctypes.c_int32(0)
        rc = lib.drone_belly_specular_mask_u8(
            img.ctypes.data_as(_C_U8_P), bm.ctypes.data_as(_C_U8_P),
            w, h,
            out_m.ctypes.data_as(_C_U8_P), out_g.ctypes.data_as(_C_U8_P),
            ctypes.byref(spec_f), ctypes.byref(has_g),
        )
        if rc == 0:
            if not has_g.value:
                return base_mask, None, 0.0
            return out_m, out_g, float(spec_f.value)

    # Fallback
    if int(img.max()) < 172:
        return base_mask, None, 0.0
    if cv2 is not None and h >= 32 and w >= 32:
        sw, sh = max(4, w // 4), max(4, h // 4)
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        bg_s = cv2.boxFilter(small, cv2.CV_16S, (9, 9), normalize=True)
        diff_s = small.astype(np.int16) - bg_s
        glare_s = ((small >= 218) | ((small >= 172) & (diff_s >= 26))).astype(np.uint8) * 255
        if cv2.countNonZero(glare_s) > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            glare_s = cv2.dilate(glare_s, k)
            glare = cv2.resize(glare_s, (w, h), interpolation=cv2.INTER_NEAREST)
            spec_frac = float(cv2.countNonZero(glare_s)) / float(sh * sw)
            return cv2.bitwise_and(bm, cv2.bitwise_not(glare)), glare, spec_frac
    return base_mask, None, 0.0


# ---------------------------------------------------------------------------
# Explicit GPU workspace teardown (safe before interpreter exit on CUDA 10.2)
# ---------------------------------------------------------------------------

def gpu_shutdown(backend=None):
    """Explicitly release cached CUDA workspaces & streams while libcudart is loaded (no-op on CPU)."""
    lib, _ = _resolve_lib(backend)
    if lib is not None and hasattr(lib, "drone_gpu_shutdown"):
        return int(lib.drone_gpu_shutdown())
    return 0


# ---------------------------------------------------------------------------
# Kernel E: Pure C++14 2D ICP, Multi-Hypothesis ICP, Polar Metrics, GridMap Tables
#           (linked into BOTH libdrone_gpu_cpu.so and libdrone_gpu_cuda.so;
#            zero extra CUDA context RAM on Jetson Nano!)
# ---------------------------------------------------------------------------

def _box_sum_2d_np(arr, r):
    h, w = arr.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.float64)
    padded = np.pad(arr.astype(np.float32), ((r + 1, r), (r + 1, r)), mode="constant")
    s = padded.cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    return (
        s[2 * r + 1:2 * r + 1 + h, 2 * r + 1:2 * r + 1 + w]
        - s[:h, 2 * r + 1:2 * r + 1 + w]
        - s[2 * r + 1:2 * r + 1 + h, :w]
        + s[:h, :w]
    )


def gridmap_thick_wall_tables(occ, normal, linear, origin, res, cellpt=None, backend=None):
    """Exact C++14 replacement for scan_loc._thick_wall_tables(m) -> (q_tab_f64 [ny,nx,2], wall_lin_bool [ny,nx])."""
    occ_u8 = np.ascontiguousarray(occ, dtype=np.uint8)
    ny, nx = int(occ_u8.shape[0]), int(occ_u8.shape[1])
    if ny == 0 or nx == 0:
        return np.zeros((ny, nx, 2), dtype=np.float64), np.zeros((ny, nx), dtype=bool)
    norm_f32 = np.ascontiguousarray(normal, dtype=np.float32)
    lin_u8 = np.ascontiguousarray(linear, dtype=np.uint8)
    cpt_f32 = np.ascontiguousarray(cellpt, dtype=np.float32) if cellpt is not None else None
    ox, oy, res_f = float(origin[0]), float(origin[1]), float(res)

    lib, _ = _resolve_lib(backend)
    if lib is not None and hasattr(lib, "drone_gridmap_thick_wall_tables"):
        q_tab = np.empty((ny, nx, 2), dtype=np.float64)
        wall_u8 = np.empty((ny, nx), dtype=np.uint8)
        rc = lib.drone_gridmap_thick_wall_tables(
            occ_u8.ctypes.data_as(_C_U8_P),
            norm_f32.ctypes.data_as(_C_F32_P),
            lin_u8.ctypes.data_as(_C_U8_P),
            cpt_f32.ctypes.data_as(_C_F32_P) if cpt_f32 is not None else None,
            nx, ny, ox, oy, res_f,
            q_tab.ctypes.data_as(_C_F64_P),
            wall_u8.ctypes.data_as(_C_U8_P),
        )
        if rc == 0:
            return q_tab, wall_u8.astype(bool)

    # Pure-NumPy/OpenCV exact fallback matching scan_loc._thick_wall_tables()
    if cpt_f32 is not None:
        q_tab = cpt_f32.astype(np.float64).copy()
    else:
        yy, xx = np.mgrid[0:ny, 0:nx]
        q_tab = np.stack([ox + (xx + 0.5) * res_f, oy + (yy + 0.5) * res_f], 2)
    occ_b = occ_u8 != 0
    oy_i, ox_i = np.nonzero(occ_b)
    if len(oy_i) == 0:
        return q_tab, (lin_u8 != 0).copy()
    nx_m = norm_f32[..., 0]
    ny_m = norm_f32[..., 1]
    has_no = occ_b & (np.hypot(nx_m, ny_m) > 0.5)
    h_f = has_no.astype(np.float32)
    c2 = np.where(has_no, nx_m * nx_m - ny_m * ny_m, np.float32(0.0))
    s2 = np.where(has_no, np.float32(2.0) * nx_m * ny_m, np.float32(0.0))
    if cv2 is not None:
        nc4 = cv2.boxFilter(h_f, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
        c2_4 = cv2.boxFilter(c2, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
        s2_4 = cv2.boxFilter(s2, cv2.CV_32F, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
        nc2 = cv2.boxFilter(h_f, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
        c2_2 = cv2.boxFilter(c2, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
        s2_2 = cv2.boxFilter(s2, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
    else:
        nc4 = _box_sum_2d_np(has_no, 4)
        c2_4 = _box_sum_2d_np(c2, 4)
        s2_4 = _box_sum_2d_np(s2, 4)
        nc2 = _box_sum_2d_np(has_no, 2)
        c2_2 = _box_sum_2d_np(c2, 2)
        s2_2 = _box_sum_2d_np(s2, 2)
    nc4_o = nc4[oy_i, ox_i]
    coh4_o = np.hypot(c2_4[oy_i, ox_i], s2_4[oy_i, ox_i]) / np.maximum(nc4_o, 1.0)
    nc2_o = nc2[oy_i, ox_i]
    coh2_o = np.hypot(c2_2[oy_i, ox_i], s2_2[oy_i, ox_i]) / np.maximum(nc2_o, 1.0)
    wall_lin = (lin_u8 != 0).copy()
    wall_lin[oy_i, ox_i] |= (nc4_o >= 12) & (coh4_o >= 0.85)
    nx0 = nx_m[oy_i, ox_i].astype(np.float64)
    ny0 = ny_m[oy_i, ox_i].astype(np.float64)
    has_n = has_no[oy_i, ox_i]
    sx = q_tab[oy_i, ox_i, 0].copy()
    sy = q_tab[oy_i, ox_i, 1].copy()
    cnt = np.ones(len(oy_i), np.int32)
    sts = {}
    for sgn in (-1, 1):
        act = has_n.copy()
        st = np.zeros(len(oy_i), np.int32)
        for step in (1, 2, 3):
            ix_s = np.rint(ox_i + sgn * step * nx0).astype(np.int32)
            iy_s = np.rint(oy_i + sgn * step * ny0).astype(np.int32)
            inb = act & (ix_s >= 0) & (ix_s < nx) & (iy_s >= 0) & (iy_s < ny)
            ix_c = np.clip(ix_s, 0, nx - 1)
            iy_c = np.clip(iy_s, 0, ny - 1)
            dot = np.abs(nx0 * nx_m[iy_c, ix_c] + ny0 * ny_m[iy_c, ix_c])
            ok_s = inb & occ_b[iy_c, ix_c] & (dot > 0.7)
            sx[ok_s] += q_tab[iy_c[ok_s], ix_c[ok_s], 0]
            sy[ok_s] += q_tab[iy_c[ok_s], ix_c[ok_s], 1]
            cnt[ok_s] += 1
            st[ok_s] += 1
            act = ok_s
        sts[sgn] = st
    int_o = (sts[1] >= 1) & (sts[-1] >= 1) & has_n & (coh2_o >= 0.75)
    if np.any(int_o):
        mx = sx[int_o] / cnt[int_o]
        my = sy[int_o] / cnt[int_o]
        proj = (mx - q_tab[oy_i[int_o], ox_i[int_o], 0]) * nx0[int_o] + (my - q_tab[oy_i[int_o], ox_i[int_o], 1]) * ny0[int_o]
        q_tab[oy_i[int_o], ox_i[int_o], 0] += proj * nx0[int_o]
        q_tab[oy_i[int_o], ox_i[int_o], 1] += proj * ny0[int_o]
    return q_tab, wall_lin


def gridmap_edt_normals(occ, res, normal_r=0.2, backend=None):
    """Exact 2D EDT + nearest indices + PCA local line normals matching scan_loc.GridMap.build().

    Returns `(dist_f32 [ny,nx], near_i32 [2,ny,nx], normal_f32 [ny,nx,2], linear_bool [ny,nx])`.
    """
    occ_u8 = np.ascontiguousarray(occ, dtype=np.uint8)
    ny, nx = int(occ_u8.shape[0]), int(occ_u8.shape[1])
    res_f = float(res)
    nr_f = float(normal_r)
    if ny == 0 or nx == 0:
        return (np.zeros((ny, nx), dtype=np.float32),
                np.zeros((2, ny, nx), dtype=np.int32),
                np.zeros((ny, nx, 2), dtype=np.float32),
                np.zeros((ny, nx), dtype=bool))

    lib, _ = _resolve_lib(backend)
    if lib is not None and hasattr(lib, "drone_gridmap_edt_normals"):
        dist = np.empty((ny, nx), dtype=np.float32)
        near_y = np.empty((ny, nx), dtype=np.int32)
        near_x = np.empty((ny, nx), dtype=np.int32)
        normal = np.empty((ny, nx, 2), dtype=np.float32)
        lin_u8 = np.empty((ny, nx), dtype=np.uint8)
        rc = lib.drone_gridmap_edt_normals(
            occ_u8.ctypes.data_as(_C_U8_P),
            nx, ny, res_f, nr_f,
            dist.ctypes.data_as(_C_F32_P),
            near_y.ctypes.data_as(_C_I32_P),
            near_x.ctypes.data_as(_C_I32_P),
            normal.ctypes.data_as(_C_F32_P),
            lin_u8.ctypes.data_as(_C_U8_P),
        )
        if rc == 0:
            near = np.stack([near_y, near_x], axis=0)
            return dist, near, normal, lin_u8.astype(bool)

    # Pure OpenCV/SciPy/NumPy fallback matching GridMap.build()
    occ_b = occ_u8 != 0
    if not occ_b.any():
        niy, nix = np.mgrid[0:ny, 0:nx]
        return (np.full((ny, nx), 1e3 * res_f, dtype=np.float32),
                np.stack([niy, nix], 0).astype(np.int32),
                np.zeros((ny, nx, 2), dtype=np.float32),
                np.zeros((ny, nx), dtype=bool))
    oy, ox = np.nonzero(occ_b)
    if (not math.isfinite(nr_f)) or nr_f < 0.0 or (not math.isfinite(res_f)) or res_f <= 0.0:
        r_clamped = 0
    else:
        max_r = max(nx, ny)
        r_ratio = nr_f / res_f
        r_clamped = max_r if r_ratio >= float(max_r) else max(0, int(round(r_ratio)))
    k = 2 * r_clamped + 1
    if cv2 is not None:
        _, lab = cv2.distanceTransformWithLabels((~occ_b).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        lmax = int(lab.max())
        ly = np.zeros(lmax + 1, np.int32)
        lx = np.zeros(lmax + 1, np.int32)
        ly[lab[oy, ox]] = oy
        lx[lab[oy, ox]] = ox
        niy = ly[lab]
        nix = lx[lab]
        dy_e = np.arange(ny, dtype=np.float32)[:, None] - niy.astype(np.float32)
        dx_e = np.arange(nx, dtype=np.float32)[None, :] - nix.astype(np.float32)
        dist = (np.sqrt(dy_e * dy_e + dx_e * dx_e) * np.float32(res_f)).astype(np.float32)
        near = np.stack([niy, nix], 0)
        o = occ_b.astype(np.float64)
        xc = (np.arange(nx, dtype=np.float64) - 0.5 * nx)[None, :]
        yc = (np.arange(ny, dtype=np.float64) - 0.5 * ny)[:, None]
        ox_, oy_ = o * xc, o * yc
        n0_o = cv2.boxFilter(o, cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)[oy, ox]
        sx_o = cv2.boxFilter(ox_, cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)[oy, ox]
        sy_o = cv2.boxFilter(oy_, cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)[oy, ox]
        sxx_o = cv2.boxFilter(ox_ * xc, cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)[oy, ox]
        syy_o = cv2.boxFilter(oy_ * yc, cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)[oy, ox]
        sxy_o = cv2.boxFilter(ox_ * yc, cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)[oy, ox]
    else:
        # Pure-NumPy 4-sweep 8SED Euclidean Distance Transform (zero scipy/cv2 dependency, Py3.6.9)
        yy = np.arange(ny, dtype=np.int32)
        xx = np.arange(nx, dtype=np.int32)
        niy = np.where(occ_b, yy[:, None], -1).astype(np.int32)
        nix = np.where(occ_b, xx[None, :], -1).astype(np.int32)
        big = np.int64(ny * ny + nx * nx + 1)
        d2 = np.where(occ_b, np.int64(0), big)
        yy64 = yy.astype(np.int64)
        xx64 = xx.astype(np.int64)

        def _relax_row(y_i, py_i):
            sy_p = niy[py_i]
            sx_p = nix[py_i]
            dy_i = np.int64(y_i)
            for dx_s in (0, -1, 1):
                if dx_s == 0:
                    sy_s, sx_s, sl_s, xv_s = sy_p, sx_p, slice(None), xx64
                elif dx_s == -1:
                    if nx <= 1:
                        continue
                    sy_s, sx_s, sl_s, xv_s = sy_p[:-1], sx_p[:-1], slice(1, None), xx64[1:]
                else:
                    if nx <= 1:
                        continue
                    sy_s, sx_s, sl_s, xv_s = sy_p[1:], sx_p[1:], slice(0, -1), xx64[:-1]
                ok_s = sy_s >= 0
                if not ok_s.any():
                    continue
                cand = np.where(ok_s, (dy_i - sy_s.astype(np.int64)) ** 2 + (xv_s - sx_s.astype(np.int64)) ** 2, big)
                better = cand < d2[y_i, sl_s]
                if better.any():
                    d2[y_i, sl_s] = np.where(better, cand, d2[y_i, sl_s])
                    niy[y_i, sl_s] = np.where(better, sy_s, niy[y_i, sl_s])
                    nix[y_i, sl_s] = np.where(better, sx_s, nix[y_i, sl_s])

        def _relax_col(x_i, px_i):
            sy_p = niy[:, px_i]
            sx_p = nix[:, px_i]
            dx_i = np.int64(x_i)
            for dy_s in (0, -1, 1):
                if dy_s == 0:
                    sy_s, sx_s, sl_s, yv_s = sy_p, sx_p, slice(None), yy64
                elif dy_s == -1:
                    if ny <= 1:
                        continue
                    sy_s, sx_s, sl_s, yv_s = sy_p[:-1], sx_p[:-1], slice(1, None), yy64[1:]
                else:
                    if ny <= 1:
                        continue
                    sy_s, sx_s, sl_s, yv_s = sy_p[1:], sx_p[1:], slice(0, -1), yy64[:-1]
                ok_s = sy_s >= 0
                if not ok_s.any():
                    continue
                cand = np.where(ok_s, (yv_s - sy_s.astype(np.int64)) ** 2 + (dx_i - sx_s.astype(np.int64)) ** 2, big)
                better = cand < d2[sl_s, x_i]
                if better.any():
                    d2[sl_s, x_i] = np.where(better, cand, d2[sl_s, x_i])
                    niy[sl_s, x_i] = np.where(better, sy_s, niy[sl_s, x_i])
                    nix[sl_s, x_i] = np.where(better, sx_s, nix[sl_s, x_i])

        for y_i in range(1, ny):
            _relax_row(y_i, y_i - 1)
        for y_i in range(ny - 2, -1, -1):
            _relax_row(y_i, y_i + 1)
        for x_i in range(1, nx):
            _relax_col(x_i, x_i - 1)
        for x_i in range(nx - 2, -1, -1):
            _relax_col(x_i, x_i + 1)
        dist = (np.sqrt(d2.astype(np.float64)) * res_f).astype(np.float32)
        near = np.stack([niy, nix], 0).astype(np.int32)
        o = occ_b.astype(np.float64)
        xc = (np.arange(nx, dtype=np.float64) - 0.5 * nx)[None, :]
        yc = (np.arange(ny, dtype=np.float64) - 0.5 * ny)[:, None]
        ox_, oy_ = o * xc, o * yc
        r = (k - 1) // 2
        n0_o = _box_sum_2d_np(o, r)[oy, ox]
        sx_o = _box_sum_2d_np(ox_, r)[oy, ox]
        sy_o = _box_sum_2d_np(oy_, r)[oy, ox]
        sxx_o = _box_sum_2d_np(ox_ * xc, r)[oy, ox]
        syy_o = _box_sum_2d_np(oy_ * yc, r)[oy, ox]
        sxy_o = _box_sum_2d_np(ox_ * yc, r)[oy, ox]
    denom = np.maximum(n0_o, 1.0)
    mx, my = sx_o / denom, sy_o / denom
    cxx = np.maximum(sxx_o / denom - mx * mx, 0.0)
    cyy = np.maximum(syy_o / denom - my * my, 0.0)
    cxy = sxy_o / denom - mx * my
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    disc = np.sqrt(np.maximum(tr * tr * 0.25 - det, 0.0))
    l1, l2 = 0.5 * tr + disc, 0.5 * tr - disc
    dx_, dy_ = cxy, l1 - cxx
    bad = np.hypot(dx_, dy_) < 1e-9
    dx_ = np.where(bad, l1 - cyy, dx_)
    dy_ = np.where(bad, cxy, dy_)
    nn = np.nan_to_num(np.hypot(dx_, dy_)) + 1e-12
    dx_, dy_ = np.nan_to_num(dx_), np.nan_to_num(dy_)
    normal = np.zeros((ny, nx, 2), np.float32)
    normal[oy, ox, 0] = (-dy_ / nn).astype(np.float32)
    normal[oy, ox, 1] = (dx_ / nn).astype(np.float32)
    linear = np.zeros((ny, nx), dtype=bool)
    linear[oy, ox] = (n0_o >= 3.0) & (l2 < 0.15 * l1)
    return dist, near, normal, linear


def _get_icp_map_cache(m, need_occ_pts=False, backend=None):
    """Lazily build and cache zero-copy contiguous C-ABI view arrays on GridMap m."""
    cached = getattr(m, "_gpu_icp_view_cache", None)
    if cached is not None:
        if not need_occ_pts or cached["occ_pts"] is not None:
            return cached
    ny, nx = int(m.ny), int(m.nx)
    if ny <= 0 or nx <= 0:
        return None
    if cached is None:
        icp_c = getattr(m, "_icp_cache", None)
        if icp_c is not None and len(icp_c) == 10:
            dist_flat, oid_flat, qx, qy, nx_a, ny_a, n_ok_b, nnx, nny, lu_b = icp_c
            dist_flat = np.ascontiguousarray(dist_flat, dtype=np.float32)
            oid_flat = np.ascontiguousarray(oid_flat, dtype=np.int32)
            qx = np.ascontiguousarray(qx, dtype=np.float64)
            qy = np.ascontiguousarray(qy, dtype=np.float64)
            nx_a = np.ascontiguousarray(nx_a, dtype=np.float64)
            ny_a = np.ascontiguousarray(ny_a, dtype=np.float64)
            n_ok_u8 = np.ascontiguousarray(n_ok_b, dtype=np.uint8)
            nnx = np.ascontiguousarray(nnx, dtype=np.float64)
            nny = np.ascontiguousarray(nny, dtype=np.float64)
            lu_u8 = np.ascontiguousarray(lu_b, dtype=np.uint8)
        else:
            tw = getattr(m, "_thick_tables", None)
            if tw is None:
                tw = gridmap_thick_wall_tables(
                    m.occ, m.normal, m.linear, m.origin, m.res,
                    cellpt=getattr(m, "cellpt", None), backend=backend,
                )
                m._thick_tables = tw
            q_tab, wall_lin = tw
            dist_flat = np.ascontiguousarray(m.dist, dtype=np.float32).ravel()
            near_flat = (m.near[0].astype(np.int32) * nx + m.near[1].astype(np.int32)).ravel()
            occ_flat_idx = np.nonzero(m.occ.ravel())[0].astype(np.int32)
            if len(occ_flat_idx) == 0:
                occ_flat_idx = np.unique(near_flat)
            remap = np.full(ny * nx, -1, dtype=np.int32)
            remap[occ_flat_idx] = np.arange(len(occ_flat_idx), dtype=np.int32)
            oid_flat = remap[near_flat]
            if np.any(oid_flat < 0):
                u_idx = np.unique(near_flat)
                remap = np.full(ny * nx, -1, dtype=np.int32)
                remap[u_idx] = np.arange(len(u_idx), dtype=np.int32)
                oid_flat = remap[near_flat]
                occ_flat_idx = u_idx
            oid_flat = np.ascontiguousarray(oid_flat, dtype=np.int32)
            oy = occ_flat_idx // nx
            ox = occ_flat_idx % nx
            qx = np.ascontiguousarray(q_tab[oy, ox, 0], dtype=np.float64)
            qy = np.ascontiguousarray(q_tab[oy, ox, 1], dtype=np.float64)
            nx_a = np.ascontiguousarray(m.normal[oy, ox, 0], dtype=np.float64)
            ny_a = np.ascontiguousarray(m.normal[oy, ox, 1], dtype=np.float64)
            n_norm = np.hypot(nx_a, ny_a)
            n_ok_b = n_norm > 0.5
            nnx = np.ascontiguousarray(np.where(n_ok_b, nx_a / np.where(n_ok_b, n_norm, 1.0), 0.0), dtype=np.float64)
            nny = np.ascontiguousarray(np.where(n_ok_b, ny_a / np.where(n_ok_b, n_norm, 1.0), 0.0), dtype=np.float64)
            n_ok_u8 = np.ascontiguousarray(n_ok_b, dtype=np.uint8)
            lu_u8 = np.ascontiguousarray(m.linear[oy, ox] | (n_ok_b & wall_lin[oy, ox]), dtype=np.uint8)

        view = _DroneIcpMapView()
        view.nx = nx
        view.ny = ny
        view.origin_x = float(m.origin[0])
        view.origin_y = float(m.origin[1])
        view.res = float(m.res)
        view.dist_flat = dist_flat.ctypes.data_as(_C_F32_P)
        view.oid_flat = oid_flat.ctypes.data_as(_C_I32_P)
        view.n_occ = int(len(qx))
        view.qx = qx.ctypes.data_as(_C_F64_P)
        view.qy = qy.ctypes.data_as(_C_F64_P)
        view.nx_a = nx_a.ctypes.data_as(_C_F64_P)
        view.ny_a = ny_a.ctypes.data_as(_C_F64_P)
        view.n_ok = n_ok_u8.ctypes.data_as(_C_U8_P)
        view.nnx = nnx.ctypes.data_as(_C_F64_P)
        view.nny = nny.ctypes.data_as(_C_F64_P)
        view.lu_base = lu_u8.ctypes.data_as(_C_U8_P)
        view.occ_pts_xy = None
        view.n_occ_pts = 0
        cached = {
            "view": view,
            "refs": (dist_flat, oid_flat, qx, qy, nx_a, ny_a, n_ok_u8, nnx, nny, lu_u8),
            "occ_pts": None,
        }
        m._gpu_icp_view_cache = cached

    if need_occ_pts and cached["occ_pts"] is None:
        occ_pts = getattr(m, "_occ_pts_f64", None)
        if occ_pts is None:
            oy_o, ox_o = np.nonzero(m.occ)
            if len(ox_o) == 0:
                occ_pts = np.zeros((0, 2), dtype=np.float64)
            else:
                occ_pts = np.column_stack([
                    float(m.origin[0]) + (ox_o.astype(np.float64) + 0.5) * float(m.res),
                    float(m.origin[1]) + (oy_o.astype(np.float64) + 0.5) * float(m.res),
                ])
            m._occ_pts_f64 = occ_pts
        occ_c = np.ascontiguousarray(occ_pts, dtype=np.float64)
        cached["occ_pts"] = occ_c
        if len(occ_c) > 0:
            cached["view"].occ_pts_xy = occ_c.ctypes.data_as(_C_F64_P)
            cached["view"].n_occ_pts = int(len(occ_c))
        else:
            cached["view"].occ_pts_xy = None
            cached["view"].n_occ_pts = 0
    return cached


def _make_icp_cfg(iters, gate, c, lam_min, sigma_r, l_char, min_pts, kernel, zhang_remap):
    cfg = _DroneIcpConfig()
    cfg.iters = int(iters)
    cfg.gate = float(gate)
    cfg.c = float(c)
    if lam_min is None:
        cfg.has_lam_min = 0
        cfg.lam_min = 0.0
    else:
        cfg.has_lam_min = 1
        cfg.lam_min = float(lam_min)
    cfg.sigma_r = float(sigma_r)
    cfg.l_char = float(l_char)
    cfg.min_pts = int(min_pts)
    cfg.kernel_id = _ICP_KERNEL_GM if str(kernel).lower() == "gm" else _ICP_KERNEL_CAUCHY
    cfg.zhang_remap = 1 if zhang_remap else 0
    return cfg


def _icp_res_to_dict(r):
    if not r.ok:
        return None
    u_perp = np.array([r.u_perp[0], r.u_perp[1]], dtype=np.float64) if r.has_u_perp else None
    cov = np.array([r.cov[i] for i in range(9)], dtype=np.float64).reshape(3, 3)
    return {
        "ok": True,
        "pose": np.array([r.pose[0], r.pose[1], r.pose[2]], dtype=np.float64),
        "cov": cov,
        "n": int(r.n_use),
        "inl": float(r.inl10),
        "inl10": float(r.inl10),
        "n_d10": int(r.n_d10),
        "n_d50": int(r.n_d50),
        "med_res": float(r.med_res),
        "rmse": float(r.rmse),
        "rank": int(r.rank),
        "lam": np.array([r.lam[0], r.lam[1], r.lam[2]], dtype=np.float64),
        "lxy": np.array([r.lxy[0], r.lxy[1]], dtype=np.float64),
        "thr": float(r.thr),
        "u_perp": u_perp,
        "iters": int(r.iters),
    }


def _polar_struct_to_dict(pm):
    return {
        "n_L": int(pm.n_L),
        "n_inl10": int(pm.n_inl10),
        "n_inl15": int(pm.n_inl15),
        "inl10": float(pm.inl10),
        "inl15": float(pm.inl15),
        "chamfer_gm": float(pm.chamfer_gm),
        "med_res": float(pm.med_res),
        "az_sectors": int(pm.az_sectors),
        "oob_frac": float(pm.oob_frac),
        "polar_nb": int(pm.polar_nb),
        "polar_agree": float(pm.polar_agree),
        "polar_pierce": float(pm.polar_pierce),
        "polar_short": float(pm.polar_short),
        "polar_conflict": float(pm.polar_conflict),
        "polar_miss_env": float(pm.polar_miss_env),
    }


def csm_icp_2d(m, L, prior, iters=15, gate=0.5, c=0.1, lam_min=None, sigma_r=0.03,
               l_char=1.4, min_pts=16, kernel="cauchy", zhang_remap=True, backend=None):
    """Exact dimensionally-scaled 2D point-to-line ICP matching scan_loc.icp() to <= 1e-4 m / 1e-4 rad.

    Supports both 'cauchy' and 'gm' robust kernels, annealed gate, adaptive eigenvalue floor, and
    Zhang/Kaess/Singh (ICRA 2016) prior-anchored nullspace remapping. Runs in pure C++14 with ZERO
    CUDA context RAM. Returns dict (matching scan_loc.icp() keys plus n_d10/n_d50/med_res/rmse/iters/ok)
    or None on insufficient points / invalid input.
    """
    if m is None or L is None or prior is None:
        return None
    L_arr = np.ascontiguousarray(np.asarray(L, dtype=np.float64))
    if L_arr.ndim != 2 or L_arr.shape[1] < 2 or len(L_arr) == 0:
        return None
    L2 = np.ascontiguousarray(L_arr[:, :2], dtype=np.float64)
    pr = np.ascontiguousarray(np.asarray(prior, dtype=np.float64).ravel()[:3])
    if pr.size < 3:
        return None

    lib, _ = _resolve_lib(backend)
    if lib is not None and hasattr(lib, "drone_csm_icp_2d"):
        mc = _get_icp_map_cache(m, need_occ_pts=False, backend=backend)
        if mc is None:
            return None
        cfg = _make_icp_cfg(iters, gate, c, lam_min, sigma_r, l_char, min_pts, kernel, zhang_remap)
        res = _DroneIcpResult()
        rc = lib.drone_csm_icp_2d(
            ctypes.byref(mc["view"]),
            L2.ctypes.data_as(_C_F64_P), int(len(L2)),
            pr.ctypes.data_as(_C_F64_P),
            ctypes.byref(cfg),
            ctypes.byref(res),
        )
        if rc == 0:
            return _icp_res_to_dict(res)

    # Fallback: delegate to scan_loc.icp if importable
    import scan_loc as _sl
    fx = _sl.icp(m, L2, pr, iters=iters, gate=gate, c=c, lam_min=lam_min, sigma_r=sigma_r,
                 l_char=l_char, min_pts=min_pts, kernel=kernel, zhang_remap=zhang_remap)
    if fx is None:
        return None
    fx = dict(fx)
    fx["ok"] = True
    fx["inl10"] = float(fx["inl"])
    return fx


def scan_polar_metrics(m, L, pose, n_bins=72, backend=None):
    """Fast C++14 72-bin 3-neighbor polar occlusion/pierce + chamfer GM metrics matching scan_loc._scan_polar_metrics()."""
    empty = {
        "n_L": 0, "n_inl10": 0, "n_inl15": 0, "inl10": 0.0, "inl15": 0.0,
        "chamfer_gm": 0.0, "med_res": 1e9, "az_sectors": 0, "oob_frac": 1.0,
        "polar_nb": 0, "polar_agree": 0.0, "polar_pierce": 1.0,
        "polar_short": 0.0, "polar_conflict": 1.0, "polar_miss_env": 1.0,
    }
    if m is None or L is None or pose is None or int(n_bins) < 1:
        return empty
    L_arr = np.ascontiguousarray(np.asarray(L, dtype=np.float64))
    if L_arr.ndim != 2 or L_arr.shape[1] < 2 or len(L_arr) == 0:
        return empty
    L2 = np.ascontiguousarray(L_arr[:, :2], dtype=np.float64)
    pr = np.ascontiguousarray(np.asarray(pose, dtype=np.float64).ravel()[:3])
    if pr.size < 3:
        return empty

    lib, _ = _resolve_lib(backend)
    if lib is not None and hasattr(lib, "drone_scan_polar_metrics"):
        mc = _get_icp_map_cache(m, need_occ_pts=True, backend=backend)
        if mc is None:
            return empty
        out = _DronePolarMetrics()
        rc = lib.drone_scan_polar_metrics(
            ctypes.byref(mc["view"]),
            L2.ctypes.data_as(_C_F64_P), int(len(L2)),
            pr.ctypes.data_as(_C_F64_P),
            int(n_bins),
            ctypes.byref(out),
        )
        if rc == 0:
            return _polar_struct_to_dict(out)

    import scan_loc as _sl
    return _sl._scan_polar_metrics(m, L2, pr, n_bins=int(n_bins))


def csm_icp_multihyp_2d(m, L, hyp_poses, iters=15, gate=0.5, c=0.1, lam_min=None, sigma_r=0.03,
                        l_char=1.4, min_pts=16, kernel="cauchy", zhang_remap=True,
                        coarse_to_fine=False, stage_gates=None, stage_iters=None,
                        compute_polar=True, polar_bins=72, min_rank=2,
                        polar_pierce_weight=0.65, max_polar_pierce=0.0, backend=None):
    """Run K pose hypotheses in ONE C++14 call with optional coarse-to-fine gate schedule
    (default 0.90 -> 0.45 -> 0.20 m) + chamfer GM score + polar pierce penalty.

    Returns dict with keys: `results` (list of dict/None), `polar` (list of dict/None),
    `scores` (list of float), `best_idx` (int, -1 if none), `n_valid` (int), `best` (dict/None).
    """
    hyps = np.ascontiguousarray(np.asarray(hyp_poses, dtype=np.float64)).reshape(-1, 3)
    n_hyp = int(hyps.shape[0])
    empty = {"results": [], "polar": [], "scores": [], "best_idx": -1, "n_valid": 0, "best": None}
    if m is None or L is None or n_hyp == 0:
        return empty
    L_arr = np.ascontiguousarray(np.asarray(L, dtype=np.float64))
    if L_arr.ndim != 2 or L_arr.shape[1] < 2 or len(L_arr) == 0:
        return {
            "results": [None] * n_hyp, "polar": [None] * n_hyp,
            "scores": [-1e9] * n_hyp, "best_idx": -1, "n_valid": 0, "best": None,
        }
    L2 = np.ascontiguousarray(L_arr[:, :2], dtype=np.float64)

    lib, _ = _resolve_lib(backend)
    if lib is not None and hasattr(lib, "drone_csm_icp_multihyp_2d"):
        mc = _get_icp_map_cache(m, need_occ_pts=bool(compute_polar), backend=backend)
        if mc is None:
            return empty
        icfg = _make_icp_cfg(iters, gate, c, lam_min, sigma_r, l_char, min_pts, kernel, zhang_remap)
        mcfg = _DroneMultiHypConfig()
        mcfg.use_coarse_to_fine = 1 if coarse_to_fine else 0
        if stage_gates is not None and len(stage_gates) > 0:
            ns = min(4, len(stage_gates))
            mcfg.n_stages = ns
            for i in range(ns):
                mcfg.stage_gates[i] = float(stage_gates[i])
                mcfg.stage_iters[i] = int(stage_iters[i]) if (stage_iters is not None and i < len(stage_iters)) else 5
        else:
            mcfg.n_stages = 0
        mcfg.compute_polar = 1 if compute_polar else 0
        mcfg.polar_bins = int(polar_bins)
        mcfg.min_rank = int(min_rank)
        mcfg.polar_pierce_weight = float(polar_pierce_weight)
        mcfg.max_polar_pierce = float(max_polar_pierce)

        res_arr = (_DroneIcpResult * n_hyp)()
        pol_arr = (_DronePolarMetrics * n_hyp)() if compute_polar else None
        sc_arr = np.full(n_hyp, -1e9, dtype=np.float64)
        best_idx = ctypes.c_int32(-1)
        n_valid = ctypes.c_int32(0)

        rc = lib.drone_csm_icp_multihyp_2d(
            ctypes.byref(mc["view"]),
            L2.ctypes.data_as(_C_F64_P), int(len(L2)),
            hyps.ctypes.data_as(_C_F64_P), n_hyp,
            ctypes.byref(icfg),
            ctypes.byref(mcfg),
            res_arr, pol_arr,
            sc_arr.ctypes.data_as(_C_F64_P),
            ctypes.byref(best_idx), ctypes.byref(n_valid),
        )
        if rc == 0:
            results = [_icp_res_to_dict(res_arr[k]) for k in range(n_hyp)]
            if compute_polar:
                polars = [_polar_struct_to_dict(pol_arr[k]) if res_arr[k].ok else None for k in range(n_hyp)]
            else:
                polars = [None] * n_hyp
            bi = int(best_idx.value)
            return {
                "results": results,
                "polar": polars,
                "scores": [float(sc_arr[k]) for k in range(n_hyp)],
                "best_idx": bi,
                "n_valid": int(n_valid.value),
                "best": results[bi] if (0 <= bi < n_hyp) else None,
            }

    # Pure-Python fallback
    results = []
    polars = []
    scores = []
    best_idx = -1
    best_sc = -1e18
    n_valid = 0
    stages = list(zip(stage_gates or (0.90, 0.45, 0.20), stage_iters or (5, 5, 10))) if coarse_to_fine else None
    for k in range(n_hyp):
        if not coarse_to_fine:
            fx = csm_icp_2d(m, L2, hyps[k], iters=iters, gate=gate, c=c, lam_min=lam_min,
                            sigma_r=sigma_r, l_char=l_char, min_pts=min_pts, kernel=kernel,
                            zhang_remap=zhang_remap, backend="numpy")
        else:
            cur_p = hyps[k]
            fx = None
            for st_i, (sg, si) in enumerate(stages):
                sk = "cauchy" if (st_i == 0 and sg > 0.50) else kernel
                fx = csm_icp_2d(m, L2, cur_p, iters=si, gate=sg, c=c, lam_min=lam_min,
                                sigma_r=sigma_r, l_char=l_char, min_pts=min_pts, kernel=sk,
                                zhang_remap=zhang_remap, backend="numpy")
                if fx is None:
                    break
                cur_p = fx["pose"]
        results.append(fx)
        if fx is None:
            polars.append(None)
            scores.append(-1e9)
            continue
        n_valid += 1
        pm = scan_polar_metrics(m, L2, fx["pose"], n_bins=polar_bins, backend="numpy") if compute_polar else None
        polars.append(pm)
        if pm is not None:
            sc = pm["chamfer_gm"] + 0.35 * fx["inl"] - 0.20 * pm["oob_frac"]
            if pm["polar_nb"] >= 8:
                sc -= float(polar_pierce_weight) * pm["polar_pierce"] + 0.15 * pm["polar_short"]
        else:
            sc = float(fx["inl"])
        if fx["rank"] == 3:
            sc += 0.05
        scores.append(sc)
        elig = (fx["rank"] >= int(min_rank))
        if elig and max_polar_pierce > 0.0 and pm is not None and pm["polar_nb"] >= 8 and pm["polar_pierce"] > max_polar_pierce:
            elig = False
        if elig and sc > best_sc:
            best_sc = sc
            best_idx = k
    return {
        "results": results,
        "polar": polars,
        "scores": scores,
        "best_idx": best_idx,
        "n_valid": n_valid,
        "best": results[best_idx] if (0 <= best_idx < n_hyp) else None,
    }
