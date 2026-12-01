# T810 plates as a quad frame (2026-11-26)

Topic doc: [../frame-t810-quad.md](../frame-t810-quad.md). Files: `real/frame/t810_quad/`.

## Inputs

- Photos on the printed A4 grid (5 mm cells, 38 x 54 cells = 190 x 270 mm):
  `~/Downloads/IMG_20261126_165523.jpg` (top plate, 1888 x 4096 px),
  `IMG_20261126_165608.jpg` and `IMG_20261126_165618.jpg` (bottom plate, two placements, 4096 x 1888).
- `~/Downloads/batoc1.STL`, the existing arm holder half: 60.4 x 12.3 x 35.1 mm. Ø16.0 groove
  with its axis on the 12.3 mm face, so two halves stack to 24.6 mm with no clamping gap.
  Ø3.14 holes at 9.9 mm from the inner end (±10.21 lateral) and Ø6.0 holes at 30.0 mm
  (±11.79). Block 37.8 mm long, half-collar to 60.4 mm, tube stop at 4.6 mm.
- `~/Downloads/tarot-ironman-650-2.snapshot.1/Tarot 650/Tarot.stp`: arm 16 x 14 mm CF, ~300 mm,
  motor at r 305 mm, 15x5 props, plates 22 mm apart. The user's real arm is ~250 mm.

## Measuring the plates

1. Grid fit (`measure/rectify.py`): homography + radial distortion (k1, k2) fitted to every
   grid crossing found on paper (692-868 points per photo). Residuals: 0.087 mm rms on the top
   photo, 0.104 and 0.101 mm on the bottom photos, max 0.21-0.37 mm. All three photos gave the
   same distortion (k1 -0.21 to -0.23).
2. Trap found: with corners picked from a thumbnail (~4 mm off) the first two bottom-plate fits
   slipped one 5 mm cell under the plate. The grid line "50" landed at 245.3 mm instead of
   250 mm. Residuals still looked OK (0.53 mm rms, or 0.22 mm with an extra polynomial
   "paper curl" term that hid the slip). Comparing the two plates caught it: x of shared features
   agreed to 0.05 mm but y differed by ~3.5 %. Fix: corners picked on full-resolution crops,
   search windows ≤2 mm, no polynomial term.
3. Parallax: plate top 2 mm above the paper, camera ~370 mm up (f ~3000 px at 8.1 px/mm).
   Outline features are scaled by 368/370 about the image-centre point; ~0.5 mm at the plate
   edge. Focal length from the homography alone was ill-conditioned (camera nearly straight down).
4. Symmetry: each photo is aligned to the rotation and centre that make the outline
   mirror-symmetric about both axes (rotation -0.18 to +0.15°). The carbon mask and grey
   image are resampled in the plate frame and the 4 mirror copies averaged. This removes the
   one-sided shadows and the carbon weave, so the small holes stand out.
5. Checks:
   - The two bottom-plate photos agree: 207.48 x 213.24 vs 207.45 x 213.10 mm, area
     33161 vs 33171 mm² (0.03 %).
   - Top vs bottom shared features (after the fix) agree to 0.1-0.4 mm. Example: Ø9 round
     hole at (92.07, 29.50) vs (92.30, 29.60).
   - Hole types were checked by eye on colour crops; small-hole size comes from comparing
     with a drawn 3.2 mm circle.

Result (plate frame, first quadrant, mirrored): see the `HOLES` table in `plates.py` and
`top_model.json` / `bot_model.json`. Outline: top 207.1 x 212.4 mm, bottom 207.3 x 212.5 mm.

## Placement

- batoc1, swept over 40-50° (0.5° steps) and 30-111 mm from the centre: 0 of 1722 placements
  keep all 8 new holes ≥2.5 mm of carbon from an edge. A bolt always falls in a cutout.
- Carbon along the 45° line (both plates): solid at 40-56 mm and 84-96 mm, with cutouts at
  60-84 mm on both sides (big cutout at +7..+30 mm lateral, triangle at -13..-23 mm).
- Tarot's own lobe holes have 1.1-2.3 mm of carbon to the edge. The new holes keep 3.5-4.7 mm.
- The existing (28.6, 49.8) hole (top Ø3.2, bottom Ø5.7) is at s 55.44, l +14.99 on the 45° arm.
  It is reused, with its partner at s 53.0, l -14.5 (4.7 mm carbon) and the outer pair at s 91.5,
  l ±12.0 (3.5 mm carbon).

## Analysis runs

- `arm_beam.py` (Euler-Bernoulli beam with a Winkler clamp and a tip mass + inertia):
  - 250 mm arm (motor r 285 mm): f1 87.8 Hz (76.3-100.1), tip 0.61 mm at 25 N.
    Batoc1 at the same spot: 83.8 Hz, 0.67 mm.
  - 300 mm arm (motor r 335 mm): 62.5 Hz, inside the 15" hover 1P band (52 Hz at 7.8 N).
- `fea_plate.py`:
  - Self-equilibrated in-plane case, P2 triangles, 16.5-19k elements: 10.7 MPa top, 9.0 MPa
    bottom, peaks at the new holes.
  - Bending (Morley): 0.009 mm and 6.1 MPa.
  - Solver checked on a square plate against Timoshenko: clamped 0.0359 vs 0.0354, simply
    supported 0.1145 vs 0.1142.

## 10" props on the 3115 900KV (user, 2026-11-26)

- Arm model inputs: tip 117 g, rotary inertia 5e-5 kg m², max 16 N. Rotor 1P for a 10" prop
  (thrust coefficient 0.11): 70 Hz at 0.4 x hover, 111 Hz at hover (6.9 N, 2.8 kg), 169 Hz at 16 N.
- `arm_length.py` sweep, motor r 190-290 mm, mode nominal (E 55 GPa, clamp 0.5x):
  - r 205: 202.8 (174.1) Hz
  - r 210: 190.3 (163.5) Hz
  - r 250: 123.3 (106.7) Hz
  - r 285: 91.2 (79.3) Hz
- Prop disc over plates + clamps: 4.5 % at r 205, 3.5 % at 210, 0.1 % at 245, 0 % from 250.
- 250 mm tube, 16 N: tip 0.39 mm, root 16.2 MPa. Plate in-plane: 6.8 MPa top, 5.8 MPa bottom.

## Clamp strength and weight cut (2026-11-26)

Question (user): is the printed clamp strong enough up to max payload, and can it be lighter?

- `clamp_fea.py`: one clamp half as P2 tetrahedra (gmsh mesh h 1.6 mm, 36.8-42.9k tets,
  178-211k dofs), PETG E 2 GPa, nu 0.38. Held only on its plate face where that plate has carbon.
  Tube load on the groove as a cosine pressure, size from `arm_beam.py` (`full=True` returns the
  Winkler line load). A direct solve needed >5 GB and >14 min per case and was stopped; the
  smoothed-aggregation AMG + CG solver (pyamg 5.1.0, rigid-body near-nullspace) takes ~5 min
  for all 6 cases of a version.
- Versions: v2 solid block 19.3 cm³; v3 waist to 12.5 mm half width (s 61-85) 16.4 cm³; v4 waist to
  11.0 mm (s 60-86, r 5) plus collar R 12.3 -> 11.5 mm, 14.9 cm³ (-23 %). v4 adopted.
- Peak von Mises (99.9th percentile), MPa:

| Case | v2 | v3 | v4 |
|---|---|---|---|
| upper, preload 400 N/bolt | 5.26 (3.63) | 6.89 (4.24) | 6.77 (4.68) |
| upper, preload 800 N/bolt | 10.51 (7.27) | 13.79 (8.48) | 13.53 (9.37) |
| upper, 24 N flight + preload | 5.25 (3.64) | 6.89 (4.24) | 6.75 (4.68) |
| lower, 24 N flight + preload | 7.81 (4.24) | 8.50 (4.87) | 7.87 (5.38) |
| lower, landing 10 g + preload | 7.17 (3.71) | 7.21 (4.24) | 7.18 (4.69) |
| lower, crash 50 N | 30.42 (13.06) | 30.86 (11.79) | 30.94 (13.20) |

- Max principal tension in the crash case: 13.0 / 12.7 / 14.1 MPa; layer pull (zz) under 3.6 MPa.
  Max |uz| under the 24 N flight load: 0.009 / 0.013 / 0.016 mm.
- Finding: 0.5 N m bolt torque (as the first README said) puts the steady stress above PETG's
  ~10 MPa creep limit in every version. README now says ~0.25 N m.
- `verify.py` on v4: all pass. `fea_plate.py` with the v4 footprint: 6.81 / 5.78 MPa in-plane,
  unchanged.
- Results: `real/frame/t810_quad/results/clampfea_v{2,3,4}.json` and `clampfea_*.png`.


## Generated clamp: topology optimisation (2026-11-26 to 27)

Question (user): is there a way to design the clamp back from the forces instead of cutting the
old one, using what 3D printing allows?

- Problem (`top_clamp.py`): design space = v2 envelope, kept skin/sleeves/stop wall, the carbon
  plate in the model held under the washers. 7 load cases (preload and arm load separate per
  half, crash per half, side knock).
- First objective had preload + flight in one case per half: the 1600 N preload swamped the arm
  load, and a coarse 2 mm run left the collar 10 x softer than v4 (0.85 vs 0.086 mm under the
  upper flight case). Split into separate cases, each scaled by its own start value.
- Solver traps:
  - damped Jacobi at 0.6 diverged inside the multigrid (lambda_max(D^-1 A) is 4-6 here); the step
    is now 4/(3 lambda_max) from a power iteration;
  - scipy smoothed-aggregation AMG setup >10 s per matrix; geometric multigrid 0.3 s.
- Kaggle (T4): float64 FE 26 s per iteration, float32 9.7 s with the same objective to 0.1 %
  (kernel `t810-clamp-bench`). Pushing a new version does NOT stop the running one (two GPU
  sessions max); the user stopped it in the web UI.
- Kernel `t810-clamp-topo2`: one process per T4, targets 6.5 / 8 / 9.5 / 11 cm3, 170 iterations,
  40 min, grey 0.9-2.1 % at the end. Results in `real/frame/t810_quad/results/kaggle/t810-clamp-topo2/`.
- Stress report, same voxel model, 99.5th percentile, preload + flight lower: v4 7.20 MPa;
  targets 6.5 / 8 / 9.5 / 11: 11.71 / 8.62 / 7.23 / 6.47 MPa. Max |u| under the upper flight load
  9.5 target 0.256 mm vs v4 0.101: a weak spot at the collar end under the groove.
- Printable part (`build_topo.py`): the slots under the groove had an 11.5 mm-wide roof; a filled
  keel (+1.0 cm3) fixed both that and the weak spot. Final parts: 9.5 target + keel 10.68 cm3,
  8 target + keel 9.50 cm3, 11 target + keel 11.77 cm3. verify.py all pass for all three.
- Final comparison: see the table in docs/frame-t810-quad.md. Chosen 10.7 cm3 (-28 % vs v4).
- Machine traps on 2026-11-27: trimesh contains() on the 100k-face part took 14.5 GB and the OOM
  killer took the Claude app with it (that, not my jobs being slow, restarted the session twice).
  voxelize.py now casts one ray per column (180 MB, 1.3 s), and heavy jobs run in
  `systemd-run --user -p MemoryMax=8G` units. Two earlier restarts were clean system reboots, and
  they wiped the scratch libraries; libraries now live in ~/.local/lib/cadpy.
- gmsh could not mesh the organic STL for the tet FEA (17 min stuck on classifySurfaces at 100k
  faces; "overlapping facets" after decimation; "could not recover boundary mesh" from a coarser
  marching-cubes surface). Left out; the voxel model is the check.

## Payload layout (2026-11-27)

Asked (2026-11-27 night): an optimal, buildable layout for the Jetson Nano A02, D430, UPS
(7 x 9 x 4 cm), 4S 510 g battery, lidar, FC, plus 16 mm x 250 mm legs, light and cheap with
parts available in Vietnam, two 200 x 200 mm FR4 sheets on hand. Gemini's 4-layer stack
(`~/.gemini/antigravity/brain/c255c224-.../drone_4layer_design_report.md`) was judged too bulky.
Answers from the user before starting: lidar = S2 Pro on a top mast; extras = MTF-01P + belly cam
(already in a soft-mounted printed pod on 2 x 6 mm aluminium rods, 120 mm behind the FC), GPS, RC
receiver, telemetry, wfb; FC between the plates; FR4 2 mm, dremel + drill; legs may move; printer
bed >= 220 mm.

Method: `layout/layout.py` holds every position, size and mass; `build_layout.py` makes the parts
with manifold3d (CadQuery was gone from the libraries; it was reinstalled later into
`~/.local/lib/cadq`); `layout_checks.py` does mass/CG, tip-over, ray checks and pairwise overlaps;
`cage_fea.py` the FEA; `render_layout.py` pictures (VTK, offscreen: the app's browser pane has no
WebGL).

Decisions and the numbers behind them:

- D430 position vs props in its image (87 x 58 deg, props as 10" discs at z 47, est.):

  | Camera centre (y, z) | level | 5 deg down | 10 deg down | 15 deg down |
  |---|---|---|---|---|
  | 120, 0 (plate height) | 9.9 % | 7.4 % | 4.2 % | 0.9 % |
  | 120, -20 | 7.9 % | 4.2 % | 0.8 % | 0 % |
  | 120, -40 | 4.5 % | 1.0 % | 0 % | 0 % |
  | 135, -40 | 2.7 % | 0.1 % | 0 % | 0 % |

  Chosen: y 109, z -40, 10 deg down, in a cradle on the front cage wall: 0 % with the real parts.
- Lidar ring at the scan plane: 0 of 720 bearings blocked at z 70 and z 60; 479 blocked at z 50
  (props, GPS). Chosen z 70 (S2 Pro window 28 mm above its base, est.) -> mast top at z 42.
- Cage: walls first 4 mm with solid flanges (front 72 g, sides 47 g each, mast 39 g; 416 g of
  printed parts in all), then 3 mm webs, lattice flanges, a split mast and a ribbed GPS disc:
  235 g + 4 leg joints. Tray FR4: automatic windows made islands round the strap slots; bars
  through every feature left 99 g; 10 hand-placed windows, each checked for >= 4 mm of FR4 to any
  hole/slot/foot: 70 g (111 g without windows).
- Overhangs (faces down > 45 deg, off the bed): GPS disc 13 mm unsupported -> 8 ribs (15 mm
  bridges); the one-piece mast bridged 48 mm inside, upside down it overhung 4.6 mm at the base
  lattice -> split into an open-top tower + a flat plate.
- Jetson rear plugs vs the pod: straight plugs (25 mm) overlap a pod starting 105 mm behind the
  centre by 1500 mm3 -> right-angle plugs (12 mm), no overlap. Pod geometry is a guess.
- Legs (CG z -30.9 mm, AUW 2973 g): vertical at s 140: tip 23.1 deg side; 12 deg splay: 31.0;
  220 mm + splay: 33.8; 200 mm vertical: 28.6. Chosen 250 mm + 12 deg splay (no cutting). Socket
  boss OD 25 (moment 7.8 N m at a 150 N one-leg landing: 6.7 MPa across the layers; OD 22 gave
  12.4 MPa).
- gmsh ("Wrong topology of boundary mesh for parametrization" at every classify angle 20-89 deg)
  and TetGen ("recoversubfaces" error, then a malloc abort) both rejected the boolean union of the
  cage parts. Working route: slice every 0.5 mm, rasterise, marching cubes, decimate to 60k faces,
  gmsh fills the volume keeping that surface (94.6k tets at h 5).

- Arm first bending mode with a leg on it (`layout/arm_leg_mode.py`, leg 49 g as point mass +
  rotary inertia about the arm's bending axis): no leg 91.2 Hz; leg at s 140 with 12 deg splay
  88.5 Hz (0 deg: 88.7); s 180: 83.9; s 200: 81.2.
- Bigger props (same thrust, 1P ~ D^-2): 11" hovers at ~92 Hz once-per-rev, 12" at ~77 Hz, both on
  or across the 88.5 Hz arm mode. Geometry would allow them (tip gaps 124 / 98 mm; D430 view clear)
  and ideal hover power drops 9 / 16 %. Not taken.
- Hover power: first guess (FM 0.6 x eta 0.8 = 0.48) gave ~481 W for 2973 g. Calibrated on PX4 log
  kakute_20261126_sess117 (log100, log101): 10.5 / 10.8 A at 16.1 / 15.9 V = 170 W, hover thrust
  estimate 0.333 / 0.341, THR_MDL_FAC 0, BAT1_CAPACITY 3300. The user: that drone had no Jetson
  (FC, ESC, motors, flow), 1.3-1.5 kg, 10x4.5 props. Momentum theory -> FM x eta 0.43 (0.39-0.48),
  full build ~534 W, 6.6 min on 4S 5000 x 0.8 (6.0-7.4); 4S 6200 at +100 g: 7.9 min; 100 g =
  0.34 min. Max thrust with thrust ~ 0.5 c + 0.5 c^2 through (0.335, 3.43 N): 15.3 N (14.2-16.4);
  rpm physics (900 KV x 15.5 V x 0.8, Ct 0.10-0.11, 10") 17.7-19.4 N. T/W 2.10. (A first reading
  that the current sensor under-reads, made before the flight's mass was known, was wrong.)
- First cage FEA (bottom plate + walls + tray, P2 tets, h 4): LOBPCG with the AMG preconditioner
  did not converge in 400 iterations (residual norms ~1e3); its "74 Hz vertical" first mode is not
  usable. Replaced by Rayleigh quotients of the static deflection shapes.

- Cage FEA (`layout/cage_fea.py`, P2 tets, h 5, 0.56-0.70 M dofs, AMG-CG, ~12 min per variant;
  Rayleigh quotient of each static shape; payload 1365 g as nodal mass). Logs
  `results/cage_fea_*.log`:

  | Variant | Vertical | Side x | Fore-aft y | Largest deflection at |
  |---|---|---|---|---|
  | base (bottom plate, 2 mm tray) | 98.1 Hz | 139.5 | 188.2 | |
  | spacers (top plate + 12 spacers) | 99.0 | 149.9 | 196.7 | tray rear edge (0.2, -95.8) |
  | spacers, tray E x8 (sensitivity) | 179.7 | 165.1 | 212.2 | |
  | base, 4 mm glued tray | 159.1 | 142.4 | 190.5 | tray rear edge |
  | base, 2 mm tray + Al angle | 142.2 | 145.8 | 187.0 | UPS bay (22, 47) |
  | spacers, 2 mm tray + Al angle | 171.6 | 164.3 | 203.3 | rear corner (72.8, -96) for side |
  | spacers, angle, rear gussets | 175.0 | 189.7 | 208.1 | |

  PETG peak never above 10.8 MPa (99.5th percentile <= 2.2), FR4 <= 12.4, carbon <= 7.3.
  Chosen: angle + spacers + gussets, 3046 g. The 4 mm glued tray with spacers did not run (gmsh
  node read after a failed decimation level; fixed afterwards by reading nodes per tet).
- Mass bookkeeping bug found: layout_checks read part masses by file name, so the side walls
  counted at the 18 g default and the lidar plate not at all (-45 g); fixed, AUW 2973 -> 3034 g,
  plus 12 g of spacers -> 3046 g.


## FC stack mount (2026-11-27)

User asked for a part that holds the Kakute H7 v1.5 + ESC stack in the T810 frame, with the whole
stack soft-mounted and the printer's +-0.15 mm error allowed for. Script `layout/fc_mount.py`, FEA
`layout/fc_mount_fea.py`, topic doc section "FC stack mount" in [../drone-layout.md](../drone-layout.md).

- Kakute H7 v1.5 (Holybro docs): 35 x 35 mm, 30.5 mm pattern, Ø4 holes with Ø3 grommets, 8 g. The
  ESC is a red BLHeli_S 4-in-1 of unknown model, so the base allows boards up to 46 x 46 mm.
- Bottom plate: ~50 x 55 mm octagon hole under the stack, so nothing to bolt to. Free hold-down
  points: the 4 silver nuts at (+-25.7, +-40.45) (6.3 mm from the nearest clamp vertex). The 4
  gold-nut standoffs at (+-15.9, +-34.55) were kept out of the load path: a PETG ear under a standoff
  would sit in the plate-to-plate preload and creep.
- Under the opening the middle wall tops out at z -23.5, not -14.5, so a keel can hang 6 mm below
  the plate top. Without it the rails are 4 mm deep (the ESC sits above them); a hand beam estimate
  put the hard-mount mode near 200 Hz, in the 1P band.
- FEA, 2 mm P2 (1 mm P2 went past a 6 GB cap in the direct solve and was stopped): 259 / 346 / 520 Hz
  (pads only), 556 / 629 Hz (rails on carbon). 10 g landing 1.4 MPa max. Base 8.55 cm3, 10.9 g solid.
- Tolerance: every fit checked at -0.15 and +0.15 mm (table in the topic doc). The hold-down hole
  went 4.0 -> 4.2 mm: at 3.85 mm printed the play only just covered the 0.3 mm plate error.
- Not checked: the grommets' stiffness (sets the soft mode), the real ESC size and ESC-FC gap,
  whether the silver nuts take a bolt from the top. Not printed.

## Hex standoffs instead of the printed side + middle walls (2026-11-27)

Asked: can M3 brass hex standoffs (Shopee "tru dong luc giac") replace the side walls and the
middle wall of the cage? `layout/standoff_cage.py` (beam + FR4 grillage frame model, ~10 s per
variant, results/standoff_cage.json). Front wall kept (it is the D430 cradle).

Standoff positions that need no new holes and miss the Jetson / UPS: bottom-plate 5.8 mm holes
(+-57.27, 0), lobe holes (+-84.6, +-25.25) (tray needs 4 ears out to x +-91: 181 mm wide, fits the
200 mm sheet), and for the rear only the arm-clamp bolts (+-73.19, -56.21) (standoff instead of
the nyloc). M3 hex 5 mm AF, 52 mm long, 2.5 mm bore.

| Design | Rigid-tray sway x / y | Lowest mode, real tray | Parts vs walls |
|---|---|---|---|
| Walls as designed (web efficiency 0.3-1.0) | 135-222 / 171-298 Hz | 73 Hz (tray under the UPS) | 0 |
| A: 6 standoffs, no rear pair | 160 / 152 Hz | 32 Hz (rear of the tray, with the Jetson, hangs free) | |
| B: 8 brass (A + rear clamp bolts) | 201 / 173 Hz (soft joints 174 / 151) | 66 Hz | -10 to -28 g |
| B, aluminium standoffs | 180 / 155 Hz (158 / 138) | 66 Hz | about -68 g |
| C: side walls kept, mid wall -> 2 brass | 137 / 187 Hz | 66 Hz | about -13 g |
| B aluminium + 10x10x1 Al rails under the tray at x +-35 | | 94 Hz | |
| B aluminium + 4 mm glued tray | | 125 Hz | |

- Strength is not the question: in B at 10 g landing the worst standoff carries 43 N tension; at
  5 g sideways 8 N shear and 0.31 N m at its ends, 25 MPa peak (brass yield 250+ MPa, M3 thread in
  brass strips at ~2 kN). Euler buckling 12 kN even pin-ended.
- Mass: a 52 mm brass hex is 7.4 g (bored through) to 9.5 g (solid middle), 8.5 g/cm3 against
  PETG's 1.27, so 8 brass weigh about what the three walls do (95.6 g). Aluminium: 2.35 g each.
- Sway stiffness of 8 standoffs is about that of the windowed walls. The 2 mm FR4 tray, not the
  walls, sets the lowest mode in both designs.
- This model holds the tray only at its bolts and gets 73 Hz for the walls design where
  cage_fea.py (wall webs bonded to the tray) gets 175 Hz. Truth is in between and the strapped
  battery (not modelled) stiffens the tray. Check with a tap test once built.
- Nylon (PA66) M3 x 50 standoffs in layout B (E 2.5 GPa dry, 1.5 GPa humid): 8 g for all 8, but
  rigid-tray sway 41 / 59 Hz (x / y) dry, 33 / 55 Hz humid; 1.2-1.8 mm payload swing at 5 g
  sideways; 46 N tension per standoff at 10 g. The 1.3 kg payload would rock at tens of Hz on 43 %
  of the drone's mass, near the attitude loop. Not usable here, and never as the arm-clamp nut
  (nylon creeps under the clamp preload).

## Lighter printed walls: X-braced trusses (2026-11-27)

The user prefers printed walls to standoffs and asked for the least print that still works.
Where the 141.6 g of walls went (volume by height band): front wall 37.5 g in web + cradle (the
cradle shelves alone ~11 g); middle wall 11.7 g in its X flange to 6 bolts and 8.6 g in 4 solid
wedge feet; each side wall 11.1 g in feet, 16.6 g in web + gussets.

Changes (`WALL_STYLE = 'truss'`): X-braced webs (`truss_windows()`, struts 3.6 mm, windows cut to
the 45 deg cone above their lowest point so none has a flat ceiling when printed flange-down),
middle and side webs 3.0 -> 2.4 mm, feet = block + 2 ribs (1.72 -> 1.11 cm3 each), middle wall
bolted at its ends only, cradle shelves -> 6 mm lips. First try with 3 mm truss webs saved only
15 g: X bracing with diamond windows leaves more solid than the old round windows, so the saving
comes from the thinner web the truss allows.

cage_fea.py, spacers + angle + gussets, h 5 mm, same 1365 g payload:

| Walls | Mass | Vertical 10 g | Side x 5 g | Fore-aft y 5 g | PETG max / 99.5 % |
|---|---|---|---|---|---|
| Windows, 3 mm (first design) | 141.6 g | 175 Hz | 190 Hz | 208 Hz | 3.2 / 1.7 MPa |
| X truss, 2.4 mm | 115.9 g | 187 Hz | 232 Hz | 264 Hz | 5.5 / 1.1 MPa |

All three now clear full-thrust once-per-rev (~165 Hz) and the fore-aft mode moved above hover
blade pass (~230 Hz). Files: results/cage_fea_spacers_truss.json/.log; the first design's result
is kept as results/cage_fea_spacers_angle_gusset_windows.json.

## Leg T-joint clamping both tubes (2026-11-27)

The user asked for the lightest printable leg joint for the 4 legs, gripping the leg like the arm
clamps grip the arm (their arm clamps fit the 16 mm tube with < 1 mm gap and do not turn). The old
joint (leg_joint_splay12 + chuT cap, 26.8 g) clamped only the arm; the leg sat in a 17.5 mm socket.

New joint (`layout/leg_joint.py`): two mirror halves split in the vertical plane through the arm, so
the 12 deg leg lies in the split plane and 4 x M3 x 20 bolts clamp both tubes. Arm-clamp fit
(axis 0.35 mm outside each split face). 11.0 g per leg. FEA `layout/leg_joint_fea.py`:

- First version (2 mm shells, bosses only, teardrop bores 0.6 mm clear): 8.2 g, but 150 N one-foot
  landing gave 70 MPa p99.5 at the arm-leg corner, and the tube wedged the halves open at the bore
  edges (contact model with a compression-only active set did not converge in 12 rounds; dropped).
- Fixes: flat bore roof tangent to the tube; a 6 mm split-face flange reaching 14 mm from both axes
  with 5 mm inside corners (I-beam flange for the in-plane leg moment).
- Sweep: see docs/drone-layout.md "Leg T-joint". Shell wall 1.6 vs 2.0 mm changes landing stress
  by 2 MPa; the flange decides it (no flange 53 MPa, 3 mm 57, 6 mm 21-23).
- Final: landing 25 MPa (away from washers/bores), preload 17.6 MPa steady (above the ~10 MPa creep
  figure: re-tighten after the first flights), grip on the arm >= 3.2 N m at mu 0.25.
- Trap: P2 consistent nodal reactions are not a pressure: sum the y component, not |normal|.

## Plate gap as built (2026-11-28)

- The user measured the built frame: 30.0 mm outside the two carbon plates, so 26.0 mm inside with
  2.0 mm plates. The design gap is 25.0 mm (2 x 12.15 mm clamp halves + 0.7 mm). The clamp halves
  probably printed ~0.5 mm taller each; fine as long as the arms can't twist by hand with the bolts tight.
- Standoffs: M3 x 25 F-F + 1.0 mm of washers (2 x 0.5 mm) each. A standoff longer than the gap
  would hold the plates off the arm clamps; a shorter one over-squeezes the PETG.
- Bolts unchanged: arm clamps M3 x 40 (grip ~30.6 mm with washers, ~8 mm left for the nyloc), FC stack
  and leg joints M3 x 20 (neither depends on the gap). Everything on top of the frame sits 1 mm higher
  (lidar scan plane z ~71 mm); the cage hangs from the bottom plate and doesn't move.

## Layout model update: front pod, real bolt masses (2026-11-28)

- The flow + belly-cam pod moved to the front today (docs/kakute-h7.md). The user's spot on the bare
  frame (12 cm ahead of the FC, 4 cm below, i.e. y ~120, z ~-35) is inside the D430 + front wall,
  and ahead of the D430 at that height it would sit in the camera image. Model: under the tray's
  front edge, y 85-125, z -68.5 to -98.5. layout_checks.py: D430 image 0 % blocked, flow cone 0 %,
  no overlaps. The rear rods are gone from the model; the pod needs a bracket (not drawn).
- Bolt masses from the list actually bought (steel M3 pan head ~0.35 g + 0.055 g/mm, nyloc 0.45 g,
  washer 0.12 g): arm clamps 52 g (not in the model before), leg joints 34 g (old joint mass 26.8 g
  per leg replaced by 11.0 + 8.6), brass standoffs + shims 45 g (was 12 g aluminium), the rest 89 g
  (was 30). About 220 g of fasteners in all.
- Result: 3021 -> 3135 g, hover 7.47 -> 7.69 N per motor, T/W 2.05 -> 1.99, ~6.5 -> ~6.1 min.
- The pod's 80 g moved 230 mm forward, so CG zero wants the battery at y -34.8; it only slides
  -15 to +5.5 (angle leg behind, pod in front; new BATT_Y_RANGE, checks clip to it). At -15 the CG
  is 3.2 mm forward. Straight USB plugs at the Jetson are fine now (checks box 30 mm deep).


## Leg T-joint retaining screw (2026-11-28)

The user asked for a screw through the leg tube so the leg cannot drop out of the joint in flight,
whatever happens to the clamp: a plain hole on one half, an M3 nut slot on the other. Added to
`layout/leg_joint.py` (`build_half(pin='head'|'nut')`; the FEA script still builds the pin-less half):

- M3 x 25 perpendicular to the split face on the leg axis, 20 mm down from the arm axis (10.1 mm
  below the leg tube's top end, 8.4 mm of carbon to the end). Head seat on A at 10.0 mm from the split
  face; B boss 12.0 mm with a 5.8 x 2.6 mm hex pocket (opens upward when printed: no overhang).
  Head seat to B face 22.7 mm, so M3 x 20 is too short; the tip ends 2.3 mm past B's face.
- Ray check on the printed STLs: 2.35 mm PETG under the head, 1.75 mm floor under the nut.
  11.0 -> 11.2 g per pair; print heights A 10.0, B 12.0 mm; no overlap with any other layout part.
- Hardware check (screw head, shank, nut, a 2.5 mm hex key straight out from the head, all 4 legs):
  no overlap with any layout part or with the joint itself; a 5.5 mm nut has 0.15 mm a side in the trap.
  Drill the tube before the nut goes in (the trap opens on B's outside face).
- Not printed yet. The clamp FEA was not re-run (the bosses sit off the loaded flange, 6 mm from the
  bottom bolt washers).

## D430 tilt 10 -> 12 deg (2026-11-28)

User asked whether the D430 should tilt to see ahead in forward flight. Answer: tilt is set by the
props, not by flight pitch (they tilt with the body). Re-ran the prop check at the real stream
(640x480, fx 390 = 79 x 63 deg; the old check used 87 x 58 and 2 mm flat props): props show below
10 deg (level 3.3 %, 5 deg 1.2 %, 9 deg 0.03 %, 5 mm coning). At 10 deg: 0.05 % with 10 mm coning,
0.28 % with 15 mm (top corners, prop_0 / prop_2). 11 deg: 0.07 % at 15 mm. 12 deg: 0 % at 15 mm.

Pitch vs speed: Kakute logs (kakute_20261126 sess116, kakute_20261128 sess118-140, steady
segments, |accel| < 0.4 m/s2) only reach 1.4 m/s; median pitch -2.3 deg at 0.5-1.0 m/s gives a
rotor-drag k ~0.5 /s (noisy; 0.3-0.7 bracket). At 3 / 4 m/s: 8.7 / 11.5 deg nose-down, top view
edge at 12 deg tilt +10.9 / +8.1 deg above the horizon.

Change: `layout.py` D430_PITCH 12; `layout_checks.py` d430_view at 640x480 fx 390 with 10 mm
coning. Rebuilt: front wall 34.8 g (was 35.1), all checks 0 (D430 view, lidar ring, flow cone,
overlaps), pack_walls ALL OK. cage_fea.py not re-run (2 deg moves the 100 g camera by under 1 mm).

## Aluminium angle dropped (2026-11-29)

Asked: the user has no 15 x 15 mm aluminium angle; what does the cage do with a bare 2 mm FR4
tray? `layout/cage_fea.py 5 spacers` on a copy with `TRAY_STIFFENER = 'none'` (truss walls, 12
plate spacers, 1365 g payload), 9.7 min:

| Case | Vertical (10 g) | Side x (5 g) | Fore-aft y (5 g) | PETG peak / 99.5 % | FR4 peak | Max displ. |
|---|---|---|---|---|---|---|
| Angle (`cage_fea_spacers_truss.json`) | 187.0 Hz | 232.3 Hz | 264.4 Hz | 5.5 / 1.1 MPa | 6.2 MPa | 0.146 mm |
| No angle (`cage_fea_spacers_truss_noangle.json`) | 189.5 Hz | 219.6 Hz | 264.4 Hz | 6.6 / 1.3 MPa | 5.3 MPa | 0.116 mm |

- The angle was sized against the first (windowed) walls, where the rear edge was the weak spot
  (98 -> 142 Hz). The truss walls + spacers already hold that edge; the angle's 17 g of mass
  cancels its stiffness in the vertical mode. Side drops 12 Hz, still 55 Hz above full thrust.
- The cleaned surface of this run was not watertight (gmsh still meshed it; 85662 tets vs 84476
  with the angle), numbers in line with the angle run.
- Design now `TRAY_STIFFENER = 'none'`: AUW 3142 -> 3125 g, hover 6.1 -> 6.2 min (est.), battery
  CG-zero position -34.8 -> -37.8 (still clipped to -15, CG 3.7 mm forward). Side-wall rear-foot
  bolts back to M3 x 10, the angle's 2 M3 x 10 + nyloc gone. The angle's leg was also the
  battery's rear stop: now only the straps hold it fore-aft.
- Not checked: the case without the plate spacers.

## Lidar mast and GPS mount from measured parts (2026-11-29)

User measured the S2 Pro with calipers (disc 71.6 mm, 22.8 mm tall, 95.9 / 96.5 mm over the ears, 36.9 between
the two tab-side ear holes, 73.8) and chose the iFlight BLITZ M10 GPS V2 (25 x 25 x 11 mm, 16 g); scan plane
60 mm above the top plate for prop clearance. Ear pattern scaled off a near top-down photo (disc as the scale):
isosceles, 40 mm across the tab side, ~79 mm to the third ear, +-2.5 mm. Code: `layout/top_mounts.py`,
`layout/top_mounts_fea.py`; topic doc: drone-layout.md "Lidar mast and GPS mount".

| Version | Mass | FEA lowest mode (bolts only held) | 10 g max vM |
|---|---|---|---|
| Lidar 1: 34 mm tube (1.8 mm) + 3 fins + flange | 26.2 g | not run (beam estimate 477 Hz rigid base) | - |
| Lidar 2: truss, rear 4 mm, crossed 3.5 mm, plain 1.2 mm webs | 12.0 g | 163 Hz sideways (238 fore-aft, 450 vertical) | 5.6 MPa |
| Lidar 3: + 5 mm front-leg rods, rear 5, crossed 4.5 | 16.1 g | 225 Hz sideways (249, 374); bars on the plate 264 (281, 441) | 13.4 MPa peak, p99.5 0.87; on the plate 3.9 |
| GPS 1: hollow column on 2 bolts | 9.3 g | - | - |
| GPS 2: strut frame on 2 bolts (one line) | 6.4 g | 129 Hz fore-aft | 17.8 MPa peak |
| GPS 3: strut frame on 4 bolts, 3.5 / 3.0 mm | 7.2 g | 517 Hz | 0.75 MPa |
| GPS 4: same, 3.0 / 2.6 mm, smaller bosses | 5.8 g | 426 Hz | 1.0 MPa |

- Method: P2 tets on a voxel-cleaned surface (cage_fea.clean_surface, 0.3 mm), sensor as a stiff dummy carrying
  its mass, AMG + CG static solves for 10 g in x/y/z, first mode per direction from the Rayleigh quotient of the
  static shape. The direct LU (and LOBPCG at 460k dofs) ran out of memory / time on the 15 GB laptop.
- 6-strut hexapod (truss model, rigid lidar on 3 pads): fore-aft mode 26-44 Hz, every strut leans back in y. Side
  diagonals (54 deg from vertical) fix it: printed as vertical webs, not rods.
- The rocking mode is set by the ear geometry (front ears 40 mm apart, third on the axis): the truss model put
  rear/crossed struts 4 -> 6 mm at +22 %, front-leg area x3 at +25 %; CG height ZE+3 to +10 changes it only 5 %.
- Full model: AUW 3135 -> 3088 g, lidar ring 0 of 720 bearings blocked at z 74.5, GPS sky 0.4 % hidden
  (was 3.2 %), no overlaps.
- 'carbon' case (base bars also held vertically, as when bolted onto the plate): lidar 264 / 281 / 441 Hz, max 3.9 MPa;
  GPS unchanged (427 Hz). Not run: the real lidar mass and CG (70 g, CG 10 mm over the ears assumed).

## 2026-11-29: crash survival estimate and the leg foot pad

Question (user): how likely is the built frame (generated clamps, T-joint legs, 2 carbon plates,
FR4 tray without windows, 3.13 kg) to survive a crash. Lumped spring-mass + energy model, failure
loads = the repo's FEA scaled linearly to PETG ~50 MPa; percentages are the share of Monte Carlo samples over
the uncertain inputs (stiffness x0.4-1.2, strength x0.8-1.65, foam x1.2-1.8 for rate), not field data.
"Survive" = flies again after new props.

- Weak links: T-joint ~300 N per foot (25 MPa at 150 N), arm clamp ~23 N m (1.71 MPa per N m at the
  99.9th percentile, generated part x1.2 v4), first whitening ~140 N per foot. Carbon arms ~83 N m.
- Per-foot stiffness on concrete ~109 N/mm (rubber cap 41 %, arm 30 %, leg 20 %, T-joint 9 %).
- Level drop, motors off, concrete: 98 % at 5 cm, 64-66 % at 10 cm, 11 % at 20 cm, ~0 % from 30 cm.
  Touchdown with motors on: 0.7 m/s 100 % (but at the whitening load), 1.0 m/s 98 %, 1.5 m/s 54 %.
- Soft wet lawn (0.5-1 MPa soil): the feet sink instead (~80 % to 1 m, crude). Firm lawn ~ concrete.
- Wall, one front motor first: 0.5 m/s 100 %, 0.75 m/s 80 %, 1 m/s 23 %, 2 m/s 0 %.
- Tip-over from standing (past 31 deg): 2.1 J, motor hits at 1.1 m/s, far over the ~0.3 J an arm
  takes elastically: props break, a clamp likely cracks on concrete.
- A post between the front props hits the D430 cradle first: fails from ~0.5 m/s; a 30-40 mm foam
  bumper ahead of it (below the lens's view) would carry 1-2 m/s.
- Fix chosen: an EVA foot pad (docs/drone-layout.md "Leg foot pad"). The footprint matters more than
  expected: 80 kg/m3 EVA on 50 x 50 mm is too stiff (68 % at 20 cm); 30 x 30 x 30 mm 99 % at 30 cm,
  30 x 30 x 50 mm 99 % at 50 cm.
- EVA data: Chen et al., Polymers 16 (2024) 34, Rusch fits for 80-180 kg/m3 (quasi-static, 50 mm samples).
- Model script for the bare-leg cases was a scratch file (not in the repo); `layout/leg_pad_drop.py`
  holds the same frame numbers for the pad.

## 2026-11-30: crash shock on the Jetson

`layout/crash_jetson.py` (table in docs/drone-layout.md "Crash loads on the Jetson"). First pass used an
instant hard stop when the grommets bottom out (bilinear 20-80 -> 1000-3000 N/mm): 0.7 m/s landing gave
115 g at the Jetson from 21 g at the tray, too harsh; the rubber stiffens progressively, so the final
model ramps to 400-1200 N/mm over 0.5 mm: 73 g. Either way the FC-type grommets under 330 g amplify
landing pulses (10-18 ms) ~3x; a hard mount follows the tray (22 g). Jetson passes 140 G only when the
battery hits the ground (legs broken) or the cage front hits a wall at ~4 m/s.
- Correction the same day: the Jetson is already mounted on 4 PE feet 13/10 x 7 mm (thegioiic IC23538)
  with M3 bolts, not grommets. PE at E 20-300 MPa gives 1100-16000 N/mm for the 4: Jetson = tray g
  (0.7 m/s landing 21 g, 1.0 m/s 30 g). Kept; the brass-standoff change made earlier that day is undone.
