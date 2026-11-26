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
