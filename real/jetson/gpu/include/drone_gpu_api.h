/*
 * drone_gpu_api.h - Stable C ABI for Jetson Nano Maxwell (sm_53) CUDA + C++14 CPU kernels.
 *
 * Both libdrone_gpu_cuda.so (CUDA 10.2, -arch=sm_53) and libdrone_gpu_cpu.so (C++14/NEON/AVX2)
 * export this exact C ABI so real/jetson/gpu/accel.py (Python 3.6 ctypes) can switch seamlessly
 * between GPU and CPU backends with verified numerical parity.
 *
 * Kernel E (icp_cpu.cpp, gridmap_cpu.cpp) is pure C++14 linked into BOTH shared libraries so
 * LiDAR ICP / polar-occlusion / GridMap thick-wall & EDT tables run at native C++14 speed with
 * ZERO extra CUDA context RAM (~55-65 MB saved per process on Jetson Nano 4 GB).
 */
#ifndef DRONE_GPU_API_H
#define DRONE_GPU_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DRONE_GPU_ABI_VERSION 1

/* Capability bitmask returned by drone_gpu_capabilities() */
#define DRONE_CAP_CPU_CPP   (1u << 0)
#define DRONE_CAP_CUDA_GPU  (1u << 1)
#define DRONE_CAP_NEON      (1u << 2)
#define DRONE_CAP_AVX2      (1u << 3)
#define DRONE_CAP_OPENMP    (1u << 4)

/* -------------------------------------------------------------------------
 * Backend introspection & explicit lifecycle
 * ------------------------------------------------------------------------- */
int         drone_gpu_abi_version(void);
uint32_t    drone_gpu_capabilities(void);
const char* drone_gpu_backend_name(void);
int         drone_gpu_device_info(char* name_buf, int name_buf_len,
                                  int* cc_major, int* cc_minor,
                                  int* sm_count, size_t* total_mem_bytes);

/* Explicitly release cached GPU streams & workspace buffers while libcudart is still loaded.
 * Workspaces are heap-allocated leaky singletons so __cxa_finalize never calls cudaFree after
 * libcudart unloads on L4T R32.7.1 / CUDA 10.2. Safe to call multiple times (no-op on CPU). */
int         drone_gpu_shutdown(void);

/* -------------------------------------------------------------------------
 * Kernel A: IR Photometric Log-LUT + Tile-CLAHE + ROI Metering +
 *           Visual Texture / Feature-Richness + Glare Soft-Clamp + Sat-Depth Mask
 * ------------------------------------------------------------------------- */

typedef struct DroneIrMetrics {
    float p50_roi;            /* exact uint8 histogram median on ::4 ROI */
    float sat_frac_roi;       /* fraction of ::4 ROI pixels >= 250 DN */
    float mean_full;          /* mean grey on ::4 full frame */
    float grad_score;         /* Zhang ICRA 2017 sat-masked top-30% Sobel gradient energy */
    float texture_score;      /* [0..100] overall visual texture / feature richness */
    float left_richness;      /* [0..100] left third richness (for perception-aware yaw) */
    float center_richness;    /* [0..100] center third richness */
    float right_richness;     /* [0..100] right third richness */
    int32_t fast_corner_est;  /* estimated FAST-like corner count on 320x240 half-res */
    int32_t glare_pixels;     /* full-res pixel count >= glare_thr (filled by process) */
    int32_t glare_applied;    /* 1 if glare soft-clamp ran, 0 otherwise */
    float grid_richness[20];  /* 4x5 (row-major) cell richness matching OpenVINS grid_y=4, grid_x=5 */
} DroneIrMetrics;

/* Single-pass ::4 ROI stats + Zhang Sobel gradient + 4x5 visual texture/FAST richness */
int drone_ir_roi_metrics_u8(
    const uint8_t* img, int width, int height,
    int roi_x0, int roi_y0, int roi_x1, int roi_y1,
    int compute_grad, int compute_texture,
    DroneIrMetrics* out_metrics);

/* Fused 256-entry LUT + OpenCV-compatible 8x8 tile CLAHE + optional glare count/bbox.
 * If clahe_clip <= 0.0f, skips CLAHE (LUT only).
 * If glare_thr > 0 and 0 < glare_count < glare_max_frac * w * h, fills glare_bbox [x0,y0,x1,y1]. */
int drone_ir_lut_clahe_u8(
    const uint8_t* src, uint8_t* dst, int width, int height,
    const uint8_t* lut256,
    float clahe_clip, int tiles_x, int tiles_y,
    int glare_thr, float glare_max_frac,
    int32_t* out_glare_count, int32_t out_glare_bbox[4]);

/* Stereo pair fused LUT + CLAHE + optional compact specular glare soft-clamp + ROI/texture metrics.
 * Processes left (src1 -> dst1) and right (src2 -> dst2) in one call (pipelined single sync). */
int drone_ir_process_pair_u8(
    const uint8_t* src1, const uint8_t* src2,
    uint8_t* dst1, uint8_t* dst2,
    int width, int height,
    const uint8_t* lut256,
    float clahe_clip, int tiles_x, int tiles_y,
    int glare_thr, float glare_max_frac,
    float glare_blob_max_frac, float glare_blob_min_density,
    int apply_glare_clamp,
    int roi_x0, int roi_y0, int roi_x1, int roi_y1,
    int compute_texture,
    DroneIrMetrics* out_metrics);

/* Fused saturated-IR depth masking (rs_ir_pub.mask_saturated_depth).
 * Sets dst[y,x] = 0 where dilated 1/4-scale (ir >= thr) mask is non-zero; returns masked frac. */
int drone_mask_saturated_depth_u16(
    const uint16_t* depth_in, const uint8_t* ir_u8,
    uint16_t* depth_out, int width, int height,
    int thr, float grow_px, float* out_masked_frac);

/* -------------------------------------------------------------------------
 * Kernel B: GPU Correlative Scan Matcher (CSM) & Multi-Resolution BnB
 * ------------------------------------------------------------------------- */

typedef struct DroneCsmPose {
    float score;
    float x;
    float y;
    float yaw;
} DroneCsmPose;

/* Opaque handle holding persistent map LUT & optional BnB max-pooled pyramid
 * (in cudaMalloc device memory on CUDA backend -> L2 / __ldg() cached on sm_53). */
typedef struct DroneCsmMap DroneCsmMap;

/* Create persistent map handle from a float32 score LUT (ny * nx, row-major) or uint8 LUT.
 * If is_u8 != 0, lut_data points to uint8_t[ny * nx] with score_scale (e.g. 255.0f).
 * If is_u8 == 0, lut_data points to float[ny * nx] with score_scale = 1.0f.
 * Also optionally builds a BnB max-pooled pyramid up to max_depth (0..8; pass 0 to skip pyramid). */
DroneCsmMap* drone_csm_map_create(
    const void* lut_data, int is_u8, float score_scale,
    int nx, int ny, float origin_x, float origin_y, float res,
    int max_depth);

void drone_csm_map_destroy(DroneCsmMap* map);

/* Dense exhaustive 3-DOF correlative scan search over (yaws x xs x ys) around center.
 * Matches scan_loc._search_vol() numerically:
 *   vol[ia * (n_x * n_y) + ix * n_y + iy] = sum_{p} lut[floor((wx - ox)/res), floor((wy - oy)/res)]
 * where wx = cx + xs[ix] + cos(ang)*lx - sin(ang)*ly, wy = cy + ys[iy] + sin(ang)*lx + cos(ang)*ly.
 * out_vol may be NULL if only out_best / out_topk is needed. */
int drone_csm_search_grid(
    const DroneCsmMap* map,
    const float* scan_xy, int n_pts,
    float center_x, float center_y, float center_yaw,
    const float* xs, int n_x,
    const float* ys, int n_y,
    const float* yaws, int n_yaw,
    float* out_vol,
    DroneCsmPose* out_best,
    DroneCsmPose* out_topk, int max_topk, int* out_n_topk,
    float nms_xy, float nms_yaw_rad);

/* Exact BnB frontier node scorer matching scan_loc._bnb_score_nodes():
 *   For node k in [0..n_nodes-1]:
 *     ia = ia_arr[k], bx = bx_arr[k], by = by_arr[k]
 *     score[k] = sum_{p=0..n_pts-1} pyr[level_h][ (iy_pts[ia*n_pts+p]+by)*nx_p + (ix_pts[ia*n_pts+p]+bx) ]
 * (OOB points contribute 0). Works on map's built-in pyramid (padded by 1 << max_depth). */
int drone_csm_bnb_score_nodes(
    const DroneCsmMap* map, int level_h,
    const int32_t* ix_pts, const int32_t* iy_pts,
    int n_angles, int n_pts,
    const int32_t* ia_arr, const int32_t* bx_arr, const int32_t* by_arr,
    int n_nodes,
    float* out_scores);

/* Full multi-level Branch-and-Bound search directly in C++/CUDA on persistent DroneCsmMap.
 * Matches scan_loc.bnb_search_batched() (exact global optimum when return_topk <= 1). */
int drone_csm_bnb_search(
    const DroneCsmMap* map,
    const float* scan_xy, int n_pts,
    float prior_x, float prior_y, float prior_yaw,
    float xy_rad, float yaw_deg, float ang_step_deg,
    int h_leaf, int h_root, float min_score_frac, int k_probe,
    DroneCsmPose* out_best, int* out_matched,
    int* out_nodes_eval, int* out_total_leaf, int* out_n_angles,
    DroneCsmPose* out_topk, int max_topk, int* out_n_topk,
    float topk_margin, float nms_xy, float nms_yaw_deg);

/* -------------------------------------------------------------------------
 * Kernel C: Fused D430 Depth -> 3D Obstacle Polar Bins + Virtual 2D LiDAR +
 *           Flying-Pixel / Sunlit-Doorway Outlier Filter
 * ------------------------------------------------------------------------- */

typedef struct DroneDepthConfig {
    float fx, fy, cx, cy;
    int   calib_w, calib_h;
    int   step;
    float inc_deg;
    int   n_bins;
    float off_deg;
    float rmin, rmax, rmax_clear;
    float above, floor_margin, floor_slope;
    float mount_pitch_rad, cam_dx, cam_dz;
    float scale;          /* 0.001f for uint16 mm */
    int   kth;
    int   min_pts;
    /* Optional outlier filtering (0 disables for exact backward compatibility).
     * Both IR-sat and flying-pixel rejections are evaluated and counted consistently
     * AFTER the height-band filter (lo_lim < d_l < h_lim) across CPU, CUDA, and NumPy. */
    int   fly_grad_mm;    /* e.g. 250 mm base discontinuity jump; 0 = off */
    float fly_rel_frac;   /* e.g. 0.12f * z relative jump; 0 = off */
    int   fly_min_nbrs;   /* min agreeing 4-neighbors out of 4 (e.g. 2); 0 = off */
    int   ir_sat_thr;     /* optional IR saturation threshold (e.g. 250); 0 = off */
} DroneDepthConfig;

/* Exact drop-in replacement for depth_obstacle.Obstacles.distances() + optional flying-pixel/IR-sat filter.
 * Writes 72 uint16_t values (cm, 65535 = UNKNOWN, rmax_cm + 1 = CLEAR). */
int drone_depth_obstacles_u16(
    const uint16_t* depth_u16, const uint8_t* ir_u8_opt,
    int width, int height,
    float roll, float pitch, float hagl,
    const DroneDepthConfig* cfg,
    uint16_t* out_dist72,
    int32_t* out_filtered_fly_pts);

/* Levelled Virtual 2D LiDAR slice from D430 depth in yaw-only body FLU frame (x fwd, y left),
 * matching scan_loc.level_scan() coordinates for sparse-scan fusion (>6 m).
 * Writes up to max_rays valid rays into out_xy [2*K], out_ranges [K], out_angles [K] (REP-103 CCW). */
int drone_depth_virtual_lidar_u16(
    const uint16_t* depth_u16, const uint8_t* ir_u8_opt,
    int width, int height,
    float roll, float pitch, float hagl,
    const DroneDepthConfig* cfg,
    float lidar_z, float z_band_lo, float z_band_hi,
    int n_rays, int ray_min_pts,
    float* out_xy, float* out_ranges, float* out_angles,
    int max_rays, int* out_n_valid);

/* -------------------------------------------------------------------------
 * Kernel D: Belly Optical Flow Hotspots (Shi-Tomasi min-eig, Patch NCC, Specular Mask)
 * ------------------------------------------------------------------------- */

/* Exact match to belly_flow._local_min_eig(img_u8, pts, blur3). */
int drone_belly_local_min_eig_u8(
    const uint8_t* img_u8, int width, int height,
    const float* pts_xy, int n_pts, int blur3,
    float* out_eigs);

/* Exact match to belly_flow._patch_ncc(g0, g1, p0, p1, half). */
int drone_belly_patch_ncc_u8(
    const uint8_t* g0, const uint8_t* g1, int width, int height,
    const float* p0_xy, const float* p1_xy, int n_pts, int half,
    float* out_ncc);

/* Fused 1/4-scale specular highlight + glare-ridge mask matching belly_flow.specular_mask().
 * Writes out_mask (bitwise_and(base_mask, ~glare)) and out_glare (0/255, optional). */
int drone_belly_specular_mask_u8(
    const uint8_t* img_u8, const uint8_t* base_mask,
    int width, int height,
    uint8_t* out_mask, uint8_t* out_glare_opt,
    float* out_spec_frac, int32_t* out_has_glare);

/* -------------------------------------------------------------------------
 * Kernel E: Pure C++14 2D Point-to-Line ICP, Multi-Hypothesis ICP,
 *           72-bin Polar Occlusion/Pierce Metrics, and GridMap Tables/EDT
 *           (linked into BOTH libdrone_gpu_cpu.so and libdrone_gpu_cuda.so;
 *            zero CUDA context RAM on Jetson Nano!)
 * ------------------------------------------------------------------------- */

#define DRONE_ICP_KERNEL_CAUCHY 0
#define DRONE_ICP_KERNEL_GM     1

/* Zero-copy view over GridMap's precomputed lookup tables (matching scan_loc._icp_cache + _grid_occ_pts). */
typedef struct DroneIcpMapView {
    int32_t nx;
    int32_t ny;
    double  origin_x;
    double  origin_y;
    double  res;
    const float*   dist_flat;    /* [ny * nx] Euclidean distance (m) */
    const int32_t* oid_flat;     /* [ny * nx] compact occupied-cell index [0..n_occ-1] */
    int32_t        n_occ;        /* length of qx/qy/nx_a/ny_a/n_ok/nnx/nny/lu_base */
    const double*  qx;           /* [n_occ] ridge-centered occupied cell x (m) */
    const double*  qy;           /* [n_occ] ridge-centered occupied cell y (m) */
    const double*  nx_a;         /* [n_occ] raw normal x */
    const double*  ny_a;         /* [n_occ] raw normal y */
    const uint8_t* n_ok;         /* [n_occ] 1 if hypot(nx_a, ny_a) > 0.5 else 0 */
    const double*  nnx;          /* [n_occ] unit normal x (0 if !n_ok) */
    const double*  nny;          /* [n_occ] unit normal y (0 if !n_ok) */
    const uint8_t* lu_base;      /* [n_occ] 1 if linear | (n_ok & wall_lin) else 0 */
    /* Optional occupied-cell centres for polar occlusion/pierce metrics */
    const double*  occ_pts_xy;   /* [2 * n_occ_pts] world (x, y) metres, may be NULL */
    int32_t        n_occ_pts;
} DroneIcpMapView;

typedef struct DroneIcpConfig {
    int32_t iters;         /* max Gauss-Newton iterations (default 15) */
    double  gate;          /* initial correspondence gate in m (default 0.5) */
    double  c;             /* robust scale parameter in m (default 0.1; GM maps 0.1 -> 0.085) */
    int32_t has_lam_min;   /* 0 = adaptive max(5.0, 0.10*w_pts); 1 = use lam_min rules */
    double  lam_min;       /* explicit eigenvalue floor when has_lam_min != 0 */
    double  sigma_r;       /* range std for covariance matrix (default 0.03) */
    double  l_char;        /* characteristic lever arm in m (scan_loc default 1.4, or 2.0) */
    int32_t min_pts;       /* minimum active correspondences (default 16) */
    int32_t kernel_id;     /* DRONE_ICP_KERNEL_CAUCHY (0) or DRONE_ICP_KERNEL_GM (1) */
    int32_t zhang_remap;   /* 1 = Zhang/Kaess/Singh ICRA 2016 prior-anchored nullspace remap */
} DroneIcpConfig;

typedef struct DroneIcpResult {
    int32_t ok;            /* 1 if converged/valid, 0 if failed/insufficient points */
    int32_t rank;          /* Hessian rank in {0, 1, 2, 3} */
    int32_t n_use;         /* active correspondences at final iteration */
    int32_t n_d10;         /* scan points with map dist < 0.10 m at final pose */
    int32_t n_d50;         /* scan points with map dist < 0.50 m at final pose */
    int32_t iters;         /* iterations executed */
    int32_t has_u_perp;    /* 1 if rank-2 corridor perpendicular axis u_perp is valid */
    double  pose[3];       /* [x, y, yaw_rad] */
    double  cov[9];        /* 3x3 row-major covariance matrix */
    double  inl10;         /* n_d10 / n_L */
    double  med_res;       /* median residual over d < 0.50 m (1e9 if n_d50 == 0) */
    double  rmse;          /* RMSE over d < 0.50 m (1e9 if n_d50 == 0) */
    double  lam[3];        /* sorted ascending scaled Hessian eigenvalues */
    double  lxy[2];        /* sorted ascending 2x2 horizontal Hessian eigenvalues */
    double  thr;           /* final adaptive eigenvalue threshold */
    double  u_perp[2];     /* unit 2D constrained axis when has_u_perp != 0, else [0, 0] */
} DroneIcpResult;

typedef struct DronePolarMetrics {
    int32_t n_L;
    int32_t n_inl10;
    int32_t n_inl15;
    int32_t az_sectors;
    int32_t polar_nb;
    double  inl10;
    double  inl15;
    double  chamfer_gm;
    double  med_res;
    double  oob_frac;
    double  polar_agree;
    double  polar_pierce;
    double  polar_short;
    double  polar_conflict;
    double  polar_miss_env;
} DronePolarMetrics;

typedef struct DroneMultiHypConfig {
    int32_t use_coarse_to_fine;   /* 1 = run staged gate schedule (default 0.90 -> 0.45 -> 0.20 m) */
    int32_t n_stages;             /* 0 = use default 3 stages; 1..4 = custom stage_gates/stage_iters */
    double  stage_gates[4];       /* per-stage initial gate (m) */
    int32_t stage_iters[4];       /* per-stage max iterations */
    int32_t compute_polar;        /* 1 = evaluate 72-bin polar metrics & chamfer GM score */
    int32_t polar_bins;           /* default 72 */
    int32_t min_rank;             /* minimum rank eligible for best_idx (default 2) */
    double  polar_pierce_weight;  /* penalty multiplier for polar_pierce in composite score (default 0.65) */
    double  max_polar_pierce;     /* > 0: hard reject hypotheses with polar_pierce > max_polar_pierce */
} DroneMultiHypConfig;

/* Exact dimensionally-scaled point-to-line 2D ICP matching scan_loc.icp() to <= 1e-4 m / 1e-4 rad. */
int drone_csm_icp_2d(
    const DroneIcpMapView* map,
    const double* scan_xy, int n_pts,
    const double prior_pose[3],
    const DroneIcpConfig* cfg,
    DroneIcpResult* out_res);

/* Fast 72-bin 3-neighbor polar occlusion/pierce + chamfer GM consistency metrics
 * matching scan_loc._scan_polar_metrics(). */
int drone_scan_polar_metrics(
    const DroneIcpMapView* map,
    const double* scan_xy, int n_pts,
    const double pose[3],
    int n_bins,
    DronePolarMetrics* out_metrics);

/* Batch K pose hypotheses (e.g. 7-16) in ONE C++14 call with optional coarse-to-fine gate
 * schedule (0.90 -> 0.45 -> 0.20 m) + chamfer GM score + polar pierce penalty. */
int drone_csm_icp_multihyp_2d(
    const DroneIcpMapView* map,
    const double* scan_xy, int n_pts,
    const double* hyp_poses, int n_hyp,
    const DroneIcpConfig* icp_cfg,
    const DroneMultiHypConfig* mh_cfg,
    DroneIcpResult* out_results,
    DronePolarMetrics* out_polar_opt,
    double* out_scores_opt,
    int32_t* out_best_idx,
    int32_t* out_n_valid);

/* Exact C++14 replacement for scan_loc._thick_wall_tables(m):
 * computes connected interior ridge-centered cell points out_q_tab [ny*nx*2] (float64)
 * and straight thick-wall mask out_wall_lin [ny*nx] (uint8). */
int drone_gridmap_thick_wall_tables(
    const uint8_t* occ,
    const float* normal_xy,
    const uint8_t* linear,
    const float* cellpt_opt,
    int nx, int ny,
    double origin_x, double origin_y, double res,
    double* out_q_tab,
    uint8_t* out_wall_lin);

/* Exact Felzenszwalb-Huttenlocher O(ny*nx) 2D Euclidean Distance Transform + nearest-cell indices
 * + centered-moment PCA local line normals & linearity mask matching scan_loc.GridMap.build(). */
int drone_gridmap_edt_normals(
    const uint8_t* occ,
    int nx, int ny,
    double res,
    double normal_r,
    float* out_dist,
    int32_t* out_near_y,
    int32_t* out_near_x,
    float* out_normal_xy,
    uint8_t* out_linear);

#ifdef __cplusplus
}
#endif

#endif /* DRONE_GPU_API_H */
