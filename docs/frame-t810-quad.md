# T810 plates as a quad frame (16 mm arms)

The Tarot TL9604 main plates (made for the T810/T960 hexacopter) used for a quad with four
16 mm arms. Measured from photos, modelled, arm placement chosen, checked with FEA and an arm
beam model. Files: `real/frame/t810_quad/`. Evidence and method: [journal/2026-11_t810-quad-frame.md](journal/2026-11_t810-quad-frame.md).

## What to build

| Item | Value |
|---|---|
| Arms | X at 45° to the plate axes. Plate frame: origin at the centre, +y along the 212 mm axis (flat ends, slots), x across (207 mm). "Front" = +y in the files; the plate is symmetric, so pick any. |
| Clamp | `out/arm_clamp_A.stl` + `out/arm_clamp_B.stl` (mirror images). Each arm uses one A and one B: A below, B above on the front-right/rear-left arms, the other way round on the other two. Print 4 of each (settings below). |
| Clamp size | 69.3 x 38.5 x 12.15 mm per half, 19.3 cm³. 12.15 mm tall. Tube groove Ø16.0 with its axis 0.35 mm above the parting face: the halves stay 0.7 mm apart on the tube, so the bolts squeeze it. That covers the user's ±0.15 mm printer error: halves 0.4-1.0 mm apart. Tube end stops at 55 mm from centre; Ø10 wire hole through the stop. The collar past the block has a flat 18 mm wide bottom: it sits on the bed and the plates. A round underside was an unprintable overhang, fixed 2026-11-26. A or B is engraved on the parting face. |
| Printing | PETG: 5 walls, 5 top/bottom layers, 40-50 % gyroid, 0.2 mm layers, plate face on the bed, no supports. Print one half first and check the 16 mm tube fit: snug by hand, not loose. Not PLA: it is stiffer (arm mode 93.3 vs 91.2 Hz) but creeps under constant bolt load and softens at ~55 °C (sun, ESC heat). |
| Plate gap | 25.0 mm (2 x 12.15 + 0.7; up to 25.6 if the grooves print small). Bolts M3 x 40 + nyloc (grip 29.0-29.6 mm), 4 per arm. OD 7 washers, plus OD 9 under the nut on the existing 5.7 mm bottom-plate hole. Tighten until the halves stop moving on the tube, ~0.5 N m. Re-check after the first flights: plastic settles. |
| Arms | 250 mm tubes, uncut (decided 2026-11-26). Motor at r 285 mm in the model, ~280 mm on the built frame (user, 2026-11-26), ~560-570 mm wheelbase. |
| Holes per arm | 1 existing + 3 new in each plate. 12 new Ø3.2 holes per plate, 24 total. |
| Plates | `out/plate_top_quad.*`, `out/plate_bot_quad.*` (STEP, STL, DXF with layer `HOLES_NEW`) |
| Print package | `out/t810_quad_print.zip`: STLs, STEP, templates, DXF, README with print settings, hardware, drilling and assembly steps |
| Drilling | Printed jig `out/drill_jig.stl` (one jig for all 8 corners, flip it for the mirrored corners) or the 1:1 paper template `out/template_<plate>.pdf` (A4 landscape, 2 pages per plate, check the 100 mm bar). |

Bolt positions (mm, first-quadrant arm; the other arms are the mirror images about x and y):

| Hole | x | y | Arm frame (s along arm, l lateral) | Note |
|---|---|---|---|---|
| reused | 28.60 | 49.80 | s 55.44, l +14.99 | existing: top plate Ø3.2, bottom plate Ø5.7 (use a washer) |
| new | 47.73 | 27.22 | s 53.00, l -14.50 | 4.7 mm carbon to the nearest edge |
| new | 56.21 | 73.19 | s 91.50, l +12.00 | 3.5 mm carbon to the nearest edge |
| new | 73.19 | 56.21 | s 91.50, l -12.00 | 3.5 mm carbon to the nearest edge |

Jig use: ream every jig hole with the 3.2 mm bit first (printed Ø3.1 on purpose, so there's no play from printer error). Then put M3 bolts through the jig into the lobe holes (84.6, 25.25) and (95.15, 40.85) (Ø3.2 in
both plates). A bolt must also drop through the jig's check hole into (28.6, 49.8). Then drill
3.2 mm through the three guide holes.

## Why this placement

- Your holder `batoc1.STL` (bolt pairs 20.1 mm apart along the arm: Ø3.14 at 9.9 mm, Ø6.0 at
  30.0 mm) fits nowhere at 40-50°: every one of 1722 positions puts a bolt in a cutout. Along the
  45° line the plates are solid only at 40-56 mm and 84-96 mm from the centre. In between are the
  big cutout (60°) and the triangle cutout (30°).
- The new clamp bolts into both solid bands: 36-38 mm between the bolt pairs instead of 20.1 mm.
  It reuses the existing (±28.6, ±49.8) hole, which exists in both plates.
- The clamp's inner end is slanted so it clears the bottom plate's silver nut flange at
  (25.7, 40.45) by 0.9 mm. Which face the flanges are on was not checked.
- All 16 bolt paths were ray-checked in the assembly: clear through both plates and both halves.

## Checks (FEA and arm model)

Setup (user, 2026-11-26): current motors, XRotor 3115 900KV with 10" props, 4S, 16 N max per
motor, 2.8 kg all-up (hover 6.9 N per motor). Arm 16 x 14 mm CF tube, ~250 mm today.
Assumed: 117 g motor + prop + mount, CF tube E 70 GPa (55-90), PETG clamp E 2 GPa.

Rotor once-per-rev (1P) frequency, 10" prop: 70 Hz in descent (0.4 x hover thrust), 111 Hz at
hover, 169 Hz at full thrust. Blade pass is twice that.

Arm length (`arm_length.py`, `results/arm_length.png`). The tube runs from the clamp's stop at
55 mm to 20 mm past the motor.

| Tube | Motor r | Wheelbase | Arm 1st mode (low E) | Tip gap | Prop disc over frame |
|---|---|---|---|---|---|
| 170 mm | 205 mm | 410 mm | 203 (174) Hz: above full-thrust 1P | 36 mm | 4.5 % |
| 175 mm | 210 mm (today's 30 x 30 cm) | 420 mm | 190 (164) Hz | 43 mm | 3.5 % |
| 210-230 mm | 245-265 mm | 490-530 mm | 108-129 (93-112) Hz: on top of hover, worst | 92-121 mm | 0 % |
| 250 mm (uncut) | 285 mm | 570 mm | 91 (79) Hz: between descent and hover | 149 mm | 0 % |

- Uncut 250 mm: no blockage, but the rotor crosses the arm mode whenever it throttles down
  to descend. Motors sit 1.8x further out than today (r 285 vs 212 mm), so roll/pitch/yaw inertia
  from the motors is ~1.8x and the current PX4 tune needs redoing.
  Done 2026-11-26 for r 280 mm: rate gains x1.2 roll/pitch, x1.5 yaw
  (`real/params/kakuteh7_px4_t810_frame.params`, set on the FC; see docs/kakute-h7-improvements.md item 6).
- 170-175 mm: the arm mode sits above every rotor speed and the geometry matches today's drone
  (the tune and `sim/models/quad_frame` carry over). Cost: 3.5-4.5 % of each disc is over the
  plates/clamps, and the disc starts at r 78-83 mm. Keep anything on the top plate under ~20 mm
  tall out at the corners (prop plane ~24 mm above the top plate, estimated).
- Avoid 210-230 mm tubes: arm mode right at hover speed.

| Check (250 mm tube, 16 N) | Result |
|---|---|
| Tip deflection | 0.39 mm (batoc1 at the same spot 0.43 mm); tube stress at the clamp exit 16.2 MPa |
| Plates in-plane (arm moments, 100 N per clamp per plate) | max 6.8 MPa (top), 5.8 MPa (bottom), at the new holes; CF plate strength ~500 MPa |
| Plates in bending (1.6 kg on the bottom plate, 0.6 kg on the top, 4 g) | 0.01 mm deflection, max 6.1 MPa |

Shorter arms only lower these loads. Plots: `results/arm_length.png`, `results/fea_*.png`.

## Plate measurements

Both plates: 207.1-207.3 x 212.4-212.5 mm (Tarot says 210 x 210), 2.0 mm. Carbon volume
61.1 cm³ (top, ~95 g) and 52.1 cm³ (bottom, ~81 g) at 1.55 g/cm³. Expected error: ±0.3 mm on
the outline and hole centres. Both plates are mirror-symmetric about x and y and share the hole
pattern where they overlap. The top plate has corner tabs at 45° (two Ø3.2 holes each, out to
r 121 mm). The bottom plate has no tabs; its edge on the arm line is at r 99.8 mm. Bottom plate:
12 gold nuts at (±15.9, ±34.55 / ±71.45 / ±98.5) and 8 silver nuts at (±25.7, ±40.45 / ±91.8).

## Open

- Weigh the motor + prop + mount and set `M_TIP` in `arm_beam.py`. The tube stays at 250 mm
  uncut (user, 2026-11-26).
- What were the Ø6.0 holes in batoc1 for? The new clamp uses M3 at all four bolts.
- Which face of the bottom plate has the nut flanges? The clamps keep clear of them either way.
- The top plate has 4 shiny marks near (±40.5, ±23.8) and (±80.8, ±34.2) that are not mirror
  symmetric, so they are not modelled as holes. They are outside the new holes and the clamps.
- Leg mounts for the 16 mm legs are not designed yet.

## Re-running

The Python libraries are not in the system Python. Install them once into a folder and point
`PYLIB` at it. Delete the numpy/scipy that pip pulls in, because the system scipy 1.11 needs
numpy 1.26:

```bash
pip install --target ~/.local/lib/cadpy --break-system-packages trimesh shapely ezdxf networkx rtree cadquery scikit-fem triangle && rm -rf ~/.local/lib/cadpy/numpy ~/.local/lib/cadpy/numpy-* ~/.local/lib/cadpy/numpy.libs ~/.local/lib/cadpy/scipy*
```

```bash
cd real/frame/t810_quad && export PYTHONPATH=~/.local/lib/cadpy:.
python3 place.py               # placement sweep for batoc1
python3 build_cad.py           # clamps, plates, assembly -> out/
python3 make_jig_template.py   # drill jig + PDF templates
python3 fea_plate.py           # plate FEA -> results/
python3 arm_beam.py            # arm modes vs motor radius -> results/
python3 arm_length.py          # 10" props: arm mode / tip gap / blockage vs motor radius
python3 verify.py              # fit check before printing (all PASS on 2026-11-26)
PYLIB=~/.local/lib/cadpy measure/measure.sh   # re-measure from the photos in ~/Downloads
```

The design numbers (angle, bolts, clamp size) are at the top of `design.py`.
