"""Jetson Nano Maxwell (sm_53) CUDA + C++14 CPU acceleration package (Python 3.6 compatible).

Backend priority (controlled via DRONE_GPU_BACKEND=auto|cuda|cpp|cpu):
  1. libdrone_gpu_cuda.so (CUDA 10.2, -arch=sm_53 on Jetson Nano + Kernel E C++14)
  2. libdrone_gpu_cpu.so  (C++14 + NEON/AVX2 shared library, works on both Nano and laptop)
  3. Pure NumPy/OpenCV fallback (when no compiled shared library is present)
"""
from .accel import (
    CsmMapHandle,
    backend_info,
    belly_local_min_eig,
    belly_patch_ncc,
    belly_specular_mask,
    csm_bnb_score_nodes,
    csm_bnb_search,
    csm_icp_2d,
    csm_icp_multihyp_2d,
    csm_search_grid,
    depth_obstacles,
    depth_virtual_lidar,
    get_backend,
    gpu_shutdown,
    gridmap_edt_normals,
    gridmap_thick_wall_tables,
    ir_lut_clahe,
    ir_process_pair,
    ir_roi_metrics,
    mask_saturated_depth,
    scan_polar_metrics,
)

__all__ = [
    "CsmMapHandle",
    "backend_info",
    "belly_local_min_eig",
    "belly_patch_ncc",
    "belly_specular_mask",
    "csm_bnb_score_nodes",
    "csm_bnb_search",
    "csm_icp_2d",
    "csm_icp_multihyp_2d",
    "csm_search_grid",
    "depth_obstacles",
    "depth_virtual_lidar",
    "get_backend",
    "gpu_shutdown",
    "gridmap_edt_normals",
    "gridmap_thick_wall_tables",
    "ir_lut_clahe",
    "ir_process_pair",
    "ir_roi_metrics",
    "mask_saturated_depth",
    "scan_polar_metrics",
]
