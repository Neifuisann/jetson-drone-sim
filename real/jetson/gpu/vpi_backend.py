"""Optional NVIDIA VPI 1.2 (JetPack 4.6.1 / L4T R32.7.1) wrapper for Jetson Nano.

Architecture notes for Tegra X1 (Jetson Nano 4 GB, L4T R32.7.1, VPI 1.2):
  - Nano has CPU, CUDA (Maxwell GM20B, 128 cores, sm_53), and VIC (Video Image Compositor).
    Nano has NO PVA (Programmable Vision Accelerator) and NO OFA (Optical Flow Accelerator).
  - VIC backend (`vpi.Backend.VIC`): fixed-function hardware rescale, remap, format convert
    (0% CPU, 0% GPU) — ideal for belly_flow 640x360 -> 160x90 downscale and 640x480 -> 80x60
    depth preview. Requires `/dev/nvhost-vic` + `/dev/nvmap` passthrough in Docker.
  - CUDA backend (`vpi.Backend.CUDA`): accelerates Pyramidal LK Optical Flow (`optflow_pyr_lk`),
    Gaussian Pyramid, Harris corners, and Stereo Disparity on Maxwell GPU.
  - 2-slot Gaussian pyramid cache (`_prev_slot` + `_curr_slot`) + reusable VPI image wrappers
    eliminate redundant per-frame `pyr_prev` rebuilds for BOTH keyframe tracking (`belly_flow.py`:
    `key_img -> curr_t`) and sequential frame-to-frame tracking (`prev -> curr_t`), cutting
    pyramid construction work in half.
  - Automatic graceful fallback to OpenCV when VPI 1.2 is not installed (laptop / non-VPI host).

Strictly Python 3.6 compatible.
"""
import os
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import vpi as _vpi
except ImportError:
    _vpi = None


def probe_vpi():
    """Return dict describing VPI 1.2 availability and usable Jetson Nano backends."""
    info = {
        "available": _vpi is not None,
        "version": getattr(_vpi, "__version__", None) if _vpi is not None else None,
        "has_cuda": False,
        "has_vic": False,
        "has_pva": False,
        "pyrlk_api": None,
        "dev_nvhost_gpu": os.path.exists("/dev/nvhost-gpu"),
        "dev_nvhost_vic": os.path.exists("/dev/nvhost-vic"),
        "dev_nvmap": os.path.exists("/dev/nvmap"),
    }
    if _vpi is not None:
        info["has_cuda"] = hasattr(_vpi, "Backend") and hasattr(_vpi.Backend, "CUDA")
        info["has_vic"] = hasattr(_vpi, "Backend") and hasattr(_vpi.Backend, "VIC")
        if hasattr(_vpi, "OpticalFlowPyrLK"):
            info["pyrlk_api"] = "class"
        elif hasattr(_vpi, "optflow_pyr_lk"):
            info["pyrlk_api"] = "func"
    return info


def _frame_sig(arr):
    """Lightweight identity + strided-grid content fingerprint (< 3 us) to safely detect
    reused or in-place mutated ring-buffer frames (including vignetted images with dark corners)."""
    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return (arr.ctypes.data, arr.shape, b"", ())
    sy = max(1, h // 8)
    sx = max(1, w // 8)
    grid = arr[::sy, ::sx].tobytes()
    if arr.ndim == 2:
        corners = (int(arr[0, w - 1]), int(arr[h - 1, 0]), int(arr[h - 1, w - 1]))
    else:
        corners = (arr[0, w - 1].tobytes(), arr[h - 1, 0].tobytes(), arr[h - 1, w - 1].tobytes())
    return (arr.ctypes.data, arr.shape, grid, corners)


class VpiPyrLKTracker(object):
    """Drop-in Pyramidal LK Optical Flow wrapper using VPI 1.2 CUDA when available, else OpenCV.

    Supports both VPI 1.2's real `vpi.OpticalFlowPyrLK` class API and `vpi.optflow_pyr_lk` function
    API. Each cached pyramid slot owns its own dedicated `vpi.Image` backing so keyframe tracking
    (`track(g0, g2)` after `track(g0, g1)`) never overwrites a live cached pyramid buffer.
    Matches `cv2.calcOpticalFlowPyrLK` return signature: `(next_pts (N,1,2) f32, status (N,1) u8, err)`.
    """

    def __init__(self, width, height, win_size=15, max_level=3, num_iters=20, eps=0.03,
                 prefer_vpi=True):
        self.width = int(width)
        self.height = int(height)
        self.win_size = int(win_size)
        self.max_level = int(max_level)
        self.num_iters = int(num_iters)
        self.eps = float(eps)
        self.use_vpi = False
        self._vpi_api = None
        self._stream = None
        # 2-slot cache: each entry is (arr_ref, sig, pyr_obj, slot_id) or None, where slot_id in {0, 1}
        # exclusively owns _vpi_img_pool[(h, w, slot_id)].
        self._vpi_prev_slot = None
        self._vpi_curr_slot = None
        self._vpi_optflow = None
        self._vpi_optflow_frame = None  # (arr_ref, sig, slot_id)
        self._vpi_img_pool = {}  # (h, w, slot_id) -> dedicated reusable vpi.Image
        self.pyr_cache_hits = 0
        self.pyr_cache_misses = 0

        if prefer_vpi and _vpi is not None:
            if hasattr(_vpi, "OpticalFlowPyrLK"):
                self._vpi_api = "class"
            elif hasattr(_vpi, "optflow_pyr_lk"):
                self._vpi_api = "func"
            if self._vpi_api is not None:
                try:
                    self._stream = _vpi.Stream() if hasattr(_vpi, "Stream") else None
                    self.use_vpi = True
                except Exception:
                    self._stream = None
                    self._vpi_api = None
                    self.use_vpi = False

    def reset(self):
        """Drop all cached VPI pyramids, optical flow handles, and image buffers."""
        self._vpi_prev_slot = None
        self._vpi_curr_slot = None
        self._vpi_optflow = None
        self._vpi_optflow_frame = None
        self._vpi_img_pool = {}

    def _vpi_wrap_or_copy(self, arr_u8, slot):
        """Copy arr_u8 into the dedicated VPI Image buffer owned by `slot` (0 or 1), else vpi.asimage."""
        h, w = arr_u8.shape[:2]
        if hasattr(_vpi, "Image") and hasattr(_vpi, "Format") and hasattr(_vpi.Format, "U8"):
            key = (h, w, int(slot))
            vimg = self._vpi_img_pool.get(key)
            if vimg is None:
                try:
                    vimg = _vpi.Image((w, h), _vpi.Format.U8)
                    self._vpi_img_pool[key] = vimg
                except Exception:
                    vimg = None
            if vimg is not None:
                try:
                    lock_fn = getattr(vimg, "lock_cpu", None)
                    if lock_fn is not None:
                        with lock_fn() as buf:
                            np.copyto(buf, arr_u8)
                        return vimg
                except Exception:
                    self._vpi_img_pool.pop(key, None)
        return _vpi.asimage(arr_u8)

    def _lookup_slot(self, arr_u8, sig):
        for slot in (self._vpi_prev_slot, self._vpi_curr_slot):
            if slot is not None and slot[0] is arr_u8 and slot[1] == sig:
                return slot[2], slot[3]
        return None

    def _run_vpi_track(self, p_u8, c_u8, p_sig, c_sig, pts0, init_pts):
        """Execute VPI CUDA PyrLK via either VPI 1.2 OpticalFlowPyrLK class or optflow_pyr_lk function."""
        arr_prev = _vpi.asarray(pts0.reshape(-1, 2))
        if self._vpi_api == "class":
            # VPI 1.2 real class API: vpi.OpticalFlowPyrLK(prev_img, prev_pts, levels)
            if (self._vpi_optflow is not None and
                    self._vpi_optflow_frame is not None and
                    self._vpi_optflow_frame[0] is p_u8 and
                    self._vpi_optflow_frame[1] == p_sig and
                    hasattr(self._vpi_optflow, "update_features")):
                self.pyr_cache_hits += 1
                p_slot = self._vpi_optflow_frame[2]
                c_slot = 1 - p_slot
                optflow = self._vpi_optflow
                optflow.update_features(arr_prev)
                v_curr = self._vpi_wrap_or_copy(c_u8, c_slot)
            else:
                self.pyr_cache_misses += 1
                p_slot = 0
                c_slot = 1
                v_prev = self._vpi_wrap_or_copy(p_u8, p_slot)
                v_curr = self._vpi_wrap_or_copy(c_u8, c_slot)
                optflow = _vpi.OpticalFlowPyrLK(v_prev, arr_prev, self.max_level + 1)
            cur_pts, status = optflow(
                v_curr,
                window=self.win_size,
                num_iters=self.num_iters,
                epsilon=self.eps,
            )
            if self._stream is not None:
                self._stream.sync()
            self._vpi_optflow = optflow
            self._vpi_optflow_frame = (c_u8, c_sig, c_slot)
            return cur_pts, status

        # Function API (`vpi.optflow_pyr_lk`): 2-slot pyramid cache with strict per-slot buffer ownership.
        # Look up BOTH inputs first and pin any hit slots so a miss never overwrites a live hit's buffer!
        p_hit = self._lookup_slot(p_u8, p_sig)
        c_hit = self._lookup_slot(c_u8, c_sig)
        pinned = set()
        if p_hit is not None:
            pinned.add(p_hit[1])
        if c_hit is not None:
            pinned.add(c_hit[1])

        if p_hit is not None:
            self.pyr_cache_hits += 1
            pyr_prev, p_slot = p_hit
        else:
            self.pyr_cache_misses += 1
            p_slot = 0 if 0 not in pinned else 1
            pinned.add(p_slot)
            v_prev = self._vpi_wrap_or_copy(p_u8, p_slot)
            pyr_prev = v_prev.gaussian_pyramid(self.max_level + 1)

        if c_hit is not None:
            self.pyr_cache_hits += 1
            pyr_curr, c_slot = c_hit
        elif c_u8 is p_u8 and c_sig == p_sig:
            self.pyr_cache_hits += 1
            pyr_curr, c_slot = pyr_prev, p_slot
        else:
            self.pyr_cache_misses += 1
            c_slot = 0 if 0 not in pinned else 1
            pinned.add(c_slot)
            v_curr = self._vpi_wrap_or_copy(c_u8, c_slot)
            pyr_curr = v_curr.gaussian_pyramid(self.max_level + 1)

        if init_pts is not None:
            p_est = np.ascontiguousarray(init_pts, dtype=np.float32).reshape(-1, 2)
            arr_est = _vpi.asarray(p_est)
        else:
            arr_est = _vpi.asarray(pts0.reshape(-1, 2).copy())
        cur_pts, status = _vpi.optflow_pyr_lk(
            pyr_prev, pyr_curr, arr_prev, arr_est,
            window=self.win_size, num_iters=self.num_iters,
            epsilon=self.eps,
        )
        if self._stream is not None:
            self._stream.sync()
        self._vpi_prev_slot = (p_u8, p_sig, pyr_prev, p_slot)
        self._vpi_curr_slot = (c_u8, c_sig, pyr_curr, c_slot)
        return cur_pts, status

    def track(self, prev_u8, curr_u8, prev_pts, init_pts=None):
        """Track prev_pts (N,1,2) or (N,2) float32 from prev_u8 -> curr_u8."""
        pts0 = np.ascontiguousarray(prev_pts, dtype=np.float32).reshape(-1, 1, 2)
        n = pts0.shape[0]
        if n == 0:
            return np.zeros((0, 1, 2), dtype=np.float32), np.zeros((0, 1), dtype=np.uint8), None

        p_u8 = prev_u8 if (isinstance(prev_u8, np.ndarray) and prev_u8.dtype == np.uint8 and prev_u8.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(prev_u8, dtype=np.uint8)
        c_u8 = curr_u8 if (isinstance(curr_u8, np.ndarray) and curr_u8.dtype == np.uint8 and curr_u8.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(curr_u8, dtype=np.uint8)

        # Guard empty/0-dim images BEFORE VPI or OpenCV (cv2.calcOpticalFlowPyrLK hangs 100% CPU on 0x0!)
        if p_u8.ndim < 2 or c_u8.ndim < 2 or p_u8.size == 0 or c_u8.size == 0:
            return pts0.copy(), np.zeros((n, 1), dtype=np.uint8), None

        if self.use_vpi and _vpi is not None:
            p_sig = _frame_sig(p_u8)
            c_sig = _frame_sig(c_u8)
            try:
                if self._stream is not None:
                    with self._stream, _vpi.Backend.CUDA:
                        cur_pts, status = self._run_vpi_track(p_u8, c_u8, p_sig, c_sig, pts0, init_pts)
                else:
                    with _vpi.Backend.CUDA:
                        cur_pts, status = self._run_vpi_track(p_u8, c_u8, p_sig, c_sig, pts0, init_pts)
                nxt = np.asarray(cur_pts.cpu(), dtype=np.float32).reshape(-1, 1, 2)
                st = (np.asarray(status.cpu(), dtype=np.uint8).reshape(-1, 1) == 0).astype(np.uint8)
                return nxt, st, None
            except Exception:
                # Never stall real-time tracking if VPI CUDA context fails
                self.use_vpi = False
                self._vpi_prev_slot = None
                self._vpi_curr_slot = None
                self._vpi_optflow = None
                self._vpi_optflow_frame = None

        if cv2 is None:
            raise RuntimeError("Neither NVIDIA VPI 1.2 nor OpenCV cv2 is available for PyrLK tracking")
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, self.num_iters, self.eps)
        if init_pts is not None:
            p_init = np.ascontiguousarray(init_pts, dtype=np.float32).reshape(-1, 1, 2).copy()
            return cv2.calcOpticalFlowPyrLK(
                p_u8, c_u8, pts0, p_init,
                winSize=(self.win_size, self.win_size),
                maxLevel=self.max_level,
                criteria=crit,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
        return cv2.calcOpticalFlowPyrLK(
            p_u8, c_u8, pts0, None,
            winSize=(self.win_size, self.win_size),
            maxLevel=self.max_level,
            criteria=crit,
        )


def vic_rescale_u8(img_u8, out_w, out_h, prefer_vpi=True):
    """Hardware VIC rescale on Jetson Nano (0% CPU / 0% GPU) with OpenCV INTER_AREA fallback."""
    out_w, out_h = int(out_w), int(out_h)
    arr = np.ascontiguousarray(img_u8, dtype=np.uint8)
    if out_w <= 0 or out_h <= 0 or arr.ndim < 2 or arr.size == 0:
        return np.zeros((max(0, out_h), max(0, out_w)), dtype=np.uint8)
    if prefer_vpi and _vpi is not None and hasattr(_vpi, "Backend") and hasattr(_vpi.Backend, "VIC"):
        try:
            with _vpi.Backend.VIC:
                vi = _vpi.asimage(arr)
                vo = vi.rescale((out_w, out_h), interp=_vpi.Interp.LINEAR)
                return np.asarray(vo.cpu(), dtype=np.uint8)
        except Exception:
            pass
    if cv2 is not None:
        return cv2.resize(arr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    # Pure NumPy nearest-neighbor fallback
    h, w = arr.shape[:2]
    ys = np.minimum(h - 1, (np.arange(out_h) * h) // out_h)
    xs = np.minimum(w - 1, (np.arange(out_w) * w) // out_w)
    return np.ascontiguousarray(arr[ys[:, None], xs[None, :]], dtype=np.uint8)
