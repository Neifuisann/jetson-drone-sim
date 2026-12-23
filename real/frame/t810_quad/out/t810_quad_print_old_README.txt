T810 plates -> quad with 16 mm arms: parts to print and how to fit them (2026-11-26)
=====================================================================================

PRINT
  arm_clamp_A.stl  x4      (letter A engraved on the flat top face; v4, lightened, 14.9 cm3)
  arm_clamp_B.stl  x4      (letter B; mirror image of A)
  drill_jig.stl    x1      (one jig does all 8 corners: turn it over for the mirrored corners)

  Material PETG (not PLA: PLA creeps under the bolt load and softens at ~55 C).
  Clamps: big flat face on the bed, no supports, 0.2 mm layers, 5 walls, 5 top/bottom,
  40-50 % gyroid. Jig: same, 3 walls is enough.
  Printer error: designed for +-0.15 mm. The halves stay 0.7 mm apart on the tube (0.4-1.0 mm
  with +-0.15 mm error), so the bolts always squeeze the tube. Print ONE clamp first and lay a
  16 mm arm in the groove: it must sit down with no side play. If the gap between two halves on
  the tube is under 0.3 mm or over 1.2 mm, tell me and I'll adjust the groove.
  Jig: all its holes are printed 3.1 mm on purpose. Ream every one with the 3.2 mm bit before
  use -> exact holes, no play.

HARDWARE (whole frame)
  16  M3 x 40 socket head bolts (grip is 29.0-29.6 mm; x35 is too short with washers)
  16  M3 nyloc nuts
  28  M3 washers, OD 7
   4  M3 large washers, OD 9 (under the nut on the 4 existing 5.7 mm holes in the bottom plate)
   2  more M3 bolts as locating pins for the drill jig
  Drill bit 3.2 mm (optional 2.0 mm pilot).

DRILL (12 holes per plate, 24 total, same positions on both plates)
  1. Jig on the plate corner. M3 bolts through the jig into the two small holes on the side lobe
     next to the 9 mm round hole. Those holes are 3.2 mm in both plates.
  2. Check: a bolt must also drop through the jig's 3rd plain hole into the existing hole
     (28.6, 49.8). If it doesn't, the jig is turned the wrong way: flip it.
  3. Drill 3.2 mm through the 3 guide holes. Back the plate with scrap wood, sharp bit, low
     speed, no pressing at the exit. Carbon dust: drill wet or with a mask.
  4. Repeat for all 4 corners and both plates.
  No jig? Print drilling/template_<plate>.pdf at 100 % on A4 landscape, check the 100 mm bar
  with a ruler, tape it on and centre-punch the red crosses.

ASSEMBLE
  Bottom plate -> lower clamp half -> arm tube (wires through the 10 mm hole at the inner end)
  -> upper clamp half (flipped, groove down) -> top plate -> 4 bolts per arm.
  Which half where: put a half on the plate and turn it until its 4 holes sit on the plate's
  4 holes (3 new + the existing one). Only one letter fits each corner that way up:
    front-right and rear-left arms: A under the tube, B on top
    front-left and rear-right arms: B under the tube, A on top
  ("front" = either flat end of the plate, along its 212 mm length)
  Tighten in a cross pattern until the halves stop sliding on the tube, then ~1/4 turn more:
  about 0.25 N m (short arm of the hex key, two fingers). NOT harder: 0.5 N m pushes the PETG
  past its creep limit and the clamp slowly loosens instead of holding better.
  Re-tighten after the first few flights: PETG settles.
  Gap between the plates is 25.0 mm (up to 25.6 mm if the grooves print small). Tube end sits 55 mm from the centre, motor at r 285 mm
  with a 250 mm tube (570 mm wheelbase).

CHECKED (verify.py, all pass on the lightened clamp)
  - Groove printed +-0.15 mm still squeezes the tube (halves 0.4-1.0 mm apart)
  - STLs are closed solids, no overhang steeper than 45 deg (no supports needed)
  - All 16 bolts straight and clear through plate / clamp / clamp / plate
  - No part runs into another in the assembly
  - Every washer and nut seat is fully on carbon
  - Clamps clear the bottom plate's gold/silver nut flanges by >= 0.9 mm
  - New holes keep >= 3.5 mm carbon to any edge (Tarot's own holes have 1.1-2.3 mm)
  - Jig locating holes land on 3.2 mm holes at all 4 corners of both plates
  - 10" prop discs start at r 158 mm, clear of the plates (121 mm) and clamps (117 mm)
  Not checked: real print tolerance (do the test print), your motor mount on the tube.

STRENGTH (clamp_fea.py, 3D FEA of each half, PETG)
  Clamp loads come from motor thrust only (16 N max per motor), not from payload: payload sits
  on the plates. Tested at 1.5 x max thrust (24 N per arm):
    steady bolt preload (0.25 N m)     6.8 MPa   (PETG long-term limit ~10 MPa)
    flight 24 N + preload              7.9 MPa   (short-term limit ~20 MPa)
    landing 10 g on the motor          7.2 MPa
    crash, 50 N down on the motor     31 MPa peak at one spot, 14 MPa tension (PETG ~40 MPa)
  Weight: 14.9 cm3 per half (was 19.3), ~19 g solid, ~151 g for all 8; with the settings above
  your slicer will show less. Flight stress is the same as the old solid block.

step/     STEP of the clamps, jig and both drilled plates (open in any CAD)
drilling/ 1:1 PDF templates and DXF drawings (layer HOLES_NEW = the 12 new holes)
