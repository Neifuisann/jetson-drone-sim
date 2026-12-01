# Relocalisation twin: laptop over wfb, Jetson onboard as backup

Status 2026-12-01: **design + offline evidence; build step 1 done** (SuperPoint as ONNX + numpy post-processing,
checked on the laptop). Nothing of this runs live yet. The pieces that exist
are offline tools on the laptop (`real/loopclose/lc.py`, `real/loopclose/fuse.py`); the evidence is in
[journal/2026-11_jetson-bench-vio.md](journal/2026-11_jetson-bench-vio.md) (sections 2026-11-30 and 2026-12-01).

## Why two

OpenVINS drifts 1-3 % of the path (0.83-3.04 m on the 70-102 m hall loops). Fixes against a map of the hall
pull it back. The laptop can do the full relocaliser (DINOv2 + SuperPoint + LightGlue, 0.65 s per query)
but only while wfb-ng carries keyframes and fixes. The Jetson Nano can do a lighter one on its GPU. Both
feed one filter on the Jetson, so:

| wfb | laptop fixes | Jetson fixes | fused pose |
|---|---|---|---|
| up | used (the better ones) | computed, only compared (health) | laptop quality |
| down > 3 s | none | used | Jetson quality, no drift |
| up again | used again | back to compare only | rate-limited back to laptop quality |
| Jetson twin failed | used | none | laptop quality while wfb holds |
| both gone / off the map | none | none | plain OpenVINS; first fix back is a flagged jump if > 1 m |

Offline test (2026-12-01, wfb down for 80 s mid-lap, 40-120 s, error against held-out laptop fixes):

| loop | laptop only | twin (Jetson fixes after 3 s without laptop ones) | Jetson only | VIO only |
|---|---|---|---|---|
| 70 m (120344 -> map 132942) | 1.25 m median | **0.23 m** | 0.22 m | 0.73 m |
| 74 m (132942 -> map 120344) | 0.79 m | **0.29 m** | 0.25 m | 1.44 m |

Without the twin an 80 s outage is worse than no fixes at all on the 70 m loop: the map <- VIO transform
fitted on one stretch of the route is wrong further along (the map bends). End-to-start stays 0.03-0.06 m
with the twin. Using the Jetson fixes always (not only when the laptop is stale) scores the same.

## The two relocalisers

| | laptop (primary) | Jetson (twin) |
|---|---|---|
| features | SuperPoint, 640 x 480, 1024 max | the same network, TensorRT FP16 on the Nano GPU |
| candidates | 2 map keyframes near the VIO-predicted pose, DINOv2 ranks them; global DINOv2 top 5 without a prior | 3 nearest map keyframes by predicted position + heading (no DINOv2); no global search |
| matching | LightGlue | mutual nearest neighbour of the descriptors, cosine >= 0.75 |
| pose | PnP RANSAC 3 px, >= 30 inliers | the same (OpenCV, CPU, ~10-15 ms) |
| walking keyframes fixed (fwd / rev) | 76 / 68 | 75 / 64 (`J_geo_nn_k3_*`) |
| fix pairs p99 | 0.93 / 0.69 m | 0.84 / 0.67 m |
| time | 0.65 s on the laptop (6 threads) | laptop CPU 0.50 s; Nano GPU estimated 0.2-0.3 s at 640 x 480, ~0.07 s at 320 x 240 (26 / 6.5 GMAC, not measured) |

- Dropping DINOv2 under the prior costs nothing (fwd 80 fixes with LightGlue vs 76 with DINOv2): the prior
  already says where to look. Dropping LightGlue costs 0-24 % of fixes (k 2), 1-6 % with 3 candidates.
- The Jetson twin cannot search the whole map: once lost (off the map, a long gap), only the laptop's global
  search finds the way back. While both are gone the drone has plain OpenVINS.
- Jetson-only runs ended 0.43 m off on the mark once (rev, the prior picked an end keyframe with a poor
  view); with the laptop present that does not happen.

## Data flow (to build)

```
Jetson                                                        laptop
 OpenVINS pose 15 Hz ─┬─> fuse (filter, rate limit, jumps) ──> vio_mavlink.py ──> FC
                      │      ^            ^
 left IR 1 Hz ────────┼──> twin_reloc (TRT SuperPoint, NN, PnP)
                      │      │ fix src=J  │ fix src=L (UDP)
                      └──> JPEG q90 + VIO pose + predicted map pose ──wfb tunnel──> reloc_server (lc.py, full)
```

- One filter, on the Jetson (fuse.py's filter ported to Python 3.6 + numpy): laptop fixes at noise x 1,
  Jetson fixes at x 1.5, Jetson fixes only once the newest laptop fix is > 3 s old. Output 0.3 m/s rate limit,
  corrections > 1.0 m as jumps (reset_counter + 1).
- The predicted map pose for the next keyframe comes from the filter and goes to both relocalisers (the
  laptop does not need its own prior).
- Map: built and loop-closed on the laptop (`lc.py map` + `close`), copied to the Jetson over the cable as a
  "lite" map: per keyframe pose, SuperPoint keypoints + descriptors (fp16), 3D points; no DINOv2. ~550
  keyframes per 70 m route ~140 MB.
- Health on the Jetson, logged and sent to the laptop window: age of the newest laptop / Jetson fix,
  laptop-vs-Jetson fix disagreement (same keyframe), mode (LAPTOP / JETSON / VIO).
- FC frame: vio_mavlink.py today re-aligns every OpenVINS session to the FC's EKF. With fusion it sends the
  fused map-frame pose, aligned once to the EKF at the start; a filter jump bumps reset_counter.

## Build order

1. **Done 2026-12-01.** `real/loopclose/sp_onnx.py`: `export` writes the conv part only (opset 13; ops Conv, MaxPool,
   Relu; outputs `semi` 1x65x60x80 and `coarse` 1x256x60x80; 5.2 MB) to `data_bench/opt_lc/superpoint_480x640.onnx`
   and `superpoint_240x320.onnx` (git-ignored; re-export any time). `post()` does softmax, NMS, border, threshold,
   top 1024 and descriptor sampling in numpy + cv2.dilate, Python 3.6-safe. Same keypoints and descriptors as
   lightglue's SuperPoint (100 %, cosine 1.00000, 40 frames); FP16 emulated 98.6 % of keypoints in place, cosine
   >= 0.9999; twin queries with it: 75-76 / 63-64 walking fixes (lightglue's 75 / 64). Needs `onnx` 1.16.2 in
   `~/src/lc_deps` (1.23 wants a newer protobuf than Ubuntu 24.04's 4.21).
2. Jetson (cable): build the engine and time it, alone and with live OpenVINS running (`vio_bench.sh`, detached):
   ```bash
   scp data_bench/opt_lc/superpoint_480x640.onnx data_bench/opt_lc/superpoint_240x320.onnx jetson:drone_ws/
   ssh jetson 'cd ~/drone_ws && /usr/src/tensorrt/bin/trtexec --onnx=superpoint_480x640.onnx --fp16 --workspace=512 --saveEngine=sp_480x640_fp16.engine'
   ssh jetson 'cd ~/drone_ws && /usr/src/tensorrt/bin/trtexec --loadEngine=sp_480x640_fp16.engine --iterations=50'
   ```
   (the same for 240x320), plus memory (`tegrastats`, 4 GB shared) and temperature.
3. `twin_reloc.py` (Jetson, Python 3.6) + lite map export; replay a recording on the Jetson, compare fixes with
   `J_geo_nn_k3_*`.
4. Filter port + vio_mavlink.py integration (fused pose, reset_counter on jumps), replayed in the ArduPilot SITL
   test before any flight.
5. Laptop `reloc_server.py` + the tunnel messages; bench walk with the wfb ground station stopped mid-lap.

Open: the Nano GPU time (step 2) decides 640 x 480 vs 320 x 240 (which needs its own map); twin_reloc and
OpenVINS share 4 A57 cores for the JPEG, PnP and descriptor work.
