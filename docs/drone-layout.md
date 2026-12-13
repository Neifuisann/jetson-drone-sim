# Drone layout: where the Jetson, D430, UPS, battery, lidar and GPS go

The T810-plate quad ([frame-t810-quad.md](frame-t810-quad.md)) carrying the autonomy kit: Jetson
Nano A02, RealSense D430, UPS (7 x 9 x 4 cm), 4S battery (155 x 46 x 35 mm, 510 g), YDLIDAR S2
Pro, GPS, Kakute H7, MTF-01P + belly camera, wfb radio, RC receiver, telemetry. Designed
2026-11-27 from the user's photos; not built yet. Files: `real/frame/t810_quad/layout/` (scripts),
`real/frame/t810_quad/out/layout/` (parts, model, template). Evidence and method:
[journal/2026-11_t810-quad-frame.md](journal/2026-11_t810-quad-frame.md) (section "Payload layout").

![model](../real/frame/t810_quad/results/layout_all_iso_front.png)

Exploded: `results/layout_exploded.png`. Leg joint on the arm: `results/layout_leg_joint.png`. Rear of the cage (gussets, bare tray edge, Jetson plug side): `results/layout_rear.png`. Print package: `out/layout/drone_layout_print.zip`
(STLs, tray template, DXF, README). Open `real/frame/t810_quad/out/layout/drone_layout_viewer.html` in a browser to turn the model
around (hover shows part names, tick boxes hide groups). More pictures:
`results/layout_core_*.png` (centre, plates see-through), `results/layout_cage_*.png`,
`results/layout_parts.png` (every part to print).

## The layout in one table

Frame: origin at the plate centre, +y = front (the FC arrow), z = 0 on the arm-tube axis. The
bottom plate's underside is z -14.5 mm, the top plate's top is z +14.5 mm.

| Item | Where | z (mm) | Why |
|---|---|---|---|
| YDLIDAR S2 Pro | top, axis 10 mm behind the centre, motor tab forward, on a printed truss mast (`lidar_mast.stl`, see "Lidar mast and GPS mount") | ears 67.5, scan plane 74.5 | scan plane 60 mm above the top plate (user, 2026-11-29: what the props need) |
| GPS (iFlight BLITZ M10 V2, 25 x 25 x 11 mm, 16 g) | top, rear, centre (0, -96), on a printed strut frame on the top plate's free holes (+-15.9, -98.5) and (+-15.9, -71.45); arrow forward | 55-66 | top 8.5 mm under the lidar's scan plane (6.6 deg below the beam, 86 mm behind the lidar axis); the compass 132 mm from the lidar's motor |
| Kakute H7 + ESC | between the plates, on the printed base `fc_mount.stl` (see "FC stack mount"), whole stack on 4 rubber grommets | ESC -4.6, FC +3.0 to +8.5 (nuts) | the bottom plate has a ~50 x 55 mm hole under the stack; the base bridges it and bolts to the 4 free silver nuts |
| RX, telemetry | between the plates, as now | -12.5 to 12.5 | unchanged |
| Flow + belly-cam pod | under the tray's front edge, top face on the tray: y 85 to 125, centred | -68.5 to -98.5 | moved front 2026-11-28 (no rear rods). The user's spot on the bare frame (12 cm ahead of the FC, 4 cm below) is inside the D430 + front wall, and anywhere ahead of the D430 at that height is in its image. Here it is below the D430's lower view edge (44 deg down) and nothing enters the MTF-01P's 42 deg cone. Needs a small bracket on the tray's front bolts (not drawn yet) |
| Cage (4 printed walls + FR4 tray) | under the bottom plate, 52 mm deep | -14.5 to -68.5 | holds the Jetson and the UPS between the bottom plate (roof) and the tray (floor). Walls are X-braced trusses (116 g for all four, see "Wall weight"). The tray's open rear edge has no stiffener since 2026-11-29 (the walls + plate spacers are enough, see "Strength and vibration"); corner gussets on the side walls brace the open rear bay |
| 12 spacers between the plates | at the wall bolt points | -12.5 to 12.5 | tie the two plates into one stiff sandwich under the cage's load |
| UPS | on the tray, front half, in a printed frame, one strap over it | -64.5 to -24.5 | its top is 4 mm under the arm-clamp bolt nuts |
| Jetson Nano A02 | on the tray, rear half, on 4 PE feet 13/10 x 7 mm with M3 bolts (as built; stiff, so a hard mount: see "Crash loads on the Jetson"), ports facing the open rear | -60.5 to -31.5 | the most protected spot on the drone: plate above, tray and battery below, walls on 3 sides |
| D430 | in a cradle on the front wall, 109 mm forward, 12 deg nose-down (10 until 2026-11-28) | centre -40 | rigid to the plates (VIO needs a fixed camera-to-FC-IMU transform). Low + tilted keeps the props out of the image: 0 % of pixels with 10 mm prop coning. Why 12 and not less: "D430 tilt" below |
| Battery | strapped under the tray, centre 15 mm behind the plate centre (rear end 3.5 mm inside the tray's rear edge) | -70.5 to -105.5 | lowest heavy item, swaps without touching anything else. It slides y -15 to +5.5 (tray edge behind, pod in front); CG zero would need -37.8, so the CG stays 3.7 mm forward (fine: ~1.7 % more thrust on the front motors). Nothing stops it sliding back except the 2 straps: pull them tight |
| wfb radio / 5 V buck (lidar) | outside the left / right wall, under the plate | about -40 | balance each other; antennas down the rear legs |
| Legs | joints moved in to 140 mm from the centre along the arm, 12 deg splay outward | feet at z -255.6 | see "Legs" |

Every mount uses holes the plates already have: no new holes in the carbon.

## Numbers (layout_checks.py, 2026-11-27)

| Check | Result |
|---|---|
| All-up mass | 3087 g (2026-11-30: Jetson on its PE feet, model 7 mm high; 2026-11-29: truss lidar mast + GPS frame, BLITZ GPS 16 g; was 3135. Parts marked est. in layout.py: weigh and re-run) |
| CG | x -0.7, y +4.6, z -31.9 mm with the battery at y -15 (its rearmost slot) |
| Inertia (roll, pitch, yaw) | 0.0370, 0.0328, 0.0551 kg m2 |
| Hover thrust | 7.69 N per motor of ~15.3 N (14.2-16.4): thrust/weight 1.99 (1.85-2.13) |
| Hover power, time | ~565 W, ~6.3 min on 4S 5000 mAh (5.7-7.0); every 100 g = 0.31 min. See "Optimization ideas" |
| Mass by group | cage contents 1295 g (Jetson, UPS, battery, cables, radio), motors+props 468, frame 410 (incl. 52 g arm-clamp bolts), mounts 368 (printed, cut, 45 g brass standoffs, 89 g other bolts), sensors 205, legs 168 (T-joints + bolts), FC sandwich 125, pod 80. Bolts and nuts in all: ~220 g |
| Printed + cut parts | front wall 35 g, middle wall 22, side walls 2 x 30, lidar mast 16, GPS frame 6, UPS frame 9, FR4 tray 69, 12 spacers ~12: 225 g; leg T-joints 4 x 11.0 g + 16 x M3 x 20 bolt sets (~2.3 g each) |
| Cage modes (FEA) | 187 Hz vertical, 232 Hz side, 264 Hz fore-aft (truss walls): above full-thrust once-per-rev (~165 Hz), fore-aft also above hover blade pass (~230 Hz) |
| Parts touching that shouldn't | none (every pair of parts, clamp-bolt nuts and Jetson plugs included) |
| Ground clearance under the battery | 150 mm |

Legs (tip-over angle = how far the drone can lean on the ground before it falls over; side =
across two feet, diagonal = over one foot):

| Legs | Foot radius | CG height | Tip side / diagonal | Battery clearance |
|---|---|---|---|---|
| 250 mm, vertical, joint at 140 mm | 140 mm | 229 mm | 22.7 / 30.8 deg | 156 mm |
| **250 mm, 12 deg splay (chosen)** | 192 mm | 224 mm | **30.6 / 40.1 deg** | 150 mm |
| 220 mm, 12 deg splay | 186 mm | 195 mm | 33.4 / 43.1 deg | 121 mm |
| 200 mm, vertical | 140 mm | 179 mm | 28.1 / 37.3 deg | 106 mm |

FEA of the cage (cage_fea.py): see "Strength and vibration" below.

## Parts

Print (PETG, 0.2 mm layers). Files in `out/layout/print/`, already in print orientation:

| File | Qty | Mass | Print |
|---|---|---|---|
| `front_wall.stl` | 1 | 35 g | web on the bed, cradle grows up. 4 walls, 30 % gyroid. The cradle's back wall bridges 16-20 mm between 4 ribs: no supports if your printer bridges 20 mm in PETG. The cradle is a back wall with 6 mm lips: the D430 is held by its 2 M3 screws or 2 zip ties through the end slots (no lens guard any more). Fixed 2026-11-30: the 8 mm screwdriver holes through the web also went through the cradle's back wall, so the screw head and washer fell through; the back wall now has 4.2 mm holes. A front wall printed before then can't take a washer (each screw sits in a closed pocket): hold the D430 with the zip ties, or reprint this wall |
| `mid_wall.stl` | 1 | 22 g | flange on the bed (upside down). 2.4 mm X-braced web, bolted at its two ends only. 4 walls, 30 % |
| `side_wall_R.stl`, `side_wall_L.stl` | 1 each | 30 g each | flange on the bed. 2.4 mm X-braced web. Mirror images: R goes on +x (right, looking forward). The gusset at the rear end braces the open rear bay sideways (side mode 164 -> 190 Hz) |
| `leg_pad_40.stl` (or `leg_pad_50.stl`, 2026-11-29) | 4 | 11.5 g (14.3) | plate on the bed, no supports, PETG, plug and collar solid. Push into the leg tube, M3 x 20-25 up the axis, EVA block glued under it. See "Leg foot pad" |
| `lidar_fit_ring.stl` | 1 | 5 g | flat, 3 mm. Print it first: lay the lidar on it (arrow to the motor tab). Every ear hole must sit inside its slot and the motor can on its 1 mm ring; if not, measure and change `LIDAR_EARS` / `LIDAR_MOTOR` in `layout/layout.py` |
| `lidar_mast.stl` | 1 | 16 g | base on the bed, no supports. PETG, 3 walls + 100 % infill (the members are 1.2-5 mm), min layer time 8 s or more (thin struts sag when hot). Replaces the old mast + plate (26 g). See "Lidar mast and GPS mount" |
| `gps_pedestal.stl` | 1 | 6 g | base on the bed, no supports, same settings (struts 2.6-3 mm). The ledge ring bridges 13 mm between strut tops |
| `ups_frame.stl` | 1 | 9 g | flat |
| `fc_mount.stl` | 1 | 10.5 g | flat top face on the bed (keels grow up), no supports, solid or 5 walls + 50 %. Ream the 4 lip holes with a 4.0 mm bit if a grommet will not go in. Fixed 2026-11-30: the two rail keels ran through the middle wall's flange and held the wall 4 mm off the plate; they now stop for 11 mm where the wall crosses. On a base printed before then, cut the two rail keels flush with the plate underside over the middle 12 mm |
| `leg_joint_A.stl` + `leg_joint_B.stl` (v3 2026-12-12; 2026-11-27 version in git) | 4 + 4 | 9.5 + 9.6 g, 19.1 g per leg | split face on the bed, no supports, solid (6 walls, 100 %), PETG (or nylon / PC; not TPU, see "v3" below). One A + one B per leg. Two halves split in the vertical plane through the arm; they clamp the arm AND the leg tube with the same 4 x M3 x 22 bolts (OD 7 washer both sides + nyloc). A has screw-head seats and B M3 nut traps for two M3 x 30 retaining screws, one across the leg and one across the arm. See "Leg T-joint" below |

Overhangs were checked by script: the largest unsupported patch per part is a 15-20 mm bridge or
the groove arch your own leg clamp already has.

Cut (FR4 2 mm, from one 200 x 200 sheet): `out/layout/tray_template.pdf` is a stick-on cutting
guide, 1:1 on A4: print at 100 %, check the 100 mm and 30 mm bars and the 200 mm sheet square,
trim the paper on that square and glue it to the sheet with its edges on the sheet edges (the tray
leaves only 2 mm to the front and rear edges). Symmetric in x, so face up or down both work.
`tray_fr4.dxf` has the same geometry (layers OUTLINE, HOLES_M3, SLOTS, WINDOWS). Rebuild both in
seconds with `build_layout.py --template`. 154 x 196 mm (the walls cage has no ears). Holes 3.2 mm, strap slots 3 x 22 mm (drill 3 mm at both ends, dremel between).
A tray cut from the 2026-11-27 template (made for the standoff cage: 183 mm wide with 4 ears) lacks the
15 wall holes: `out/layout/tray_add_holes.pdf` (`layout/tray_add_holes.py`) marks just those, with the
old holes in grey to line the paper up. The two middle-wall end holes (x +-56) sit 1.3 mm inboard of the old
standoff holes (x +-57.3): open those into short slots. The ears can stay.
The 10 windows are optional: 69 g with them, 111 g without. FR4 dust is glass fibre: cut wet
or outdoors with a mask. The second FR4 sheet is a spare (or glue it under the first as a 4 mm
tray: 70 g heavier, only worth it if flight logs show a cage vibration at 150-190 Hz).

No aluminium angle since 2026-11-29: with the truss walls and the 12 plate spacers the bare 2 mm
rear edge simulates as stiff as with it (189.5 vs 187 Hz vertical, "Strength and vibration").
`TRAY_STIFFENER = 'angle'` in layout.py still builds the old 15 x 15 x 1.5 mm, 146 mm part.

Buy (all common in Vietnamese hobby shops):

Nyloc rule: bolt length >= grip + washers + 4 mm (M3 nyloc height) + 1 mm (2 threads out). Longer is fine; shorter and the nylon ring does not lock (checked 2026-11-28).

| Item | Qty | For |
|---|---|---|
| M3 x 25 hex aluminium standoffs, female-female + 24 M3 flat washers (0.5 mm) | 12 | between the plates at (+-15.9, +-34.55), (+-57.27, 0), (+-84.6, +-25.25), (+-15.9, 98.5). The built frame's gap is 26.0 mm (2026-11-28), so each standoff gets 2 washers (1.0 mm) at one end: snug, slides in by hand with the clamp bolts tight. Too long holds the plates off the arm clamps; too short over-squeezes them |
| M3 x 10 bolts | 8 | from below through the wall flanges into 8 of those standoffs: front (+-15.9, 98.5), middle (+-57.27, 0), sides (+-84.6, +-25.25) |
| M3 x 8 bolts | 4 | from below straight through the plate's gold nuts into the 4 centre standoffs (+-15.9, +-34.55): no wall flange there any more |
| M3 x 8 bolts | 8 + 2 | from above through the top plate into the standoffs (8; the other 4 are the lidar mast's); front wall's 2 silver-nut bolts from below |
| M3 x 12 bolts + nyloc | 8 | side walls through the other 8 lobe holes (head inside the sandwich). Grip 5 mm (plate 2 + flange 3): M3 x 10 would leave the nyloc's nylon barely engaged |
| M3 x 10 button-head + M3 nuts | 15 + 15 | tray to the walls: 12 nuts drop into the side slots of the wall feet, 3 sit on the front wall's bottom flange |
| M3 x 12 + nyloc | 4 | UPS frame to the tray (grip 5 mm: tab 3 + tray 2; M3 x 8 is too short for a nyloc) |
| M3 x 10 + washer OD 7 | 4 | lidar mast into the 4 centre standoffs, from above |
| M3 x (ear height + 5..7) + plain M3 nut + washer | 3 | lidar ears to the mast's pads: the nut slides into the pad's side channel, the bolt goes down through the ear (M3 x 20 for 13 mm ears: measure the ears) |
| M3 x 6 + plain M3 nut | 4 | GPS frame to the top plate's free holes (+-15.9, -98.5) and (+-15.9, -71.45): nut pressed into each base boss from below first, bolt up from inside the plate sandwich (head between the plates, L-key from the open rear) |
| VHB foam tape + 1 zip tie | | GPS on the ledge ring; the tie goes round the ring and over the module |
| PE feet 13 x 10 x 7 mm, M3 hole (thegioiic IC23538, as built) + M3 x 20 button head + nyloc + OD 7 washer | 4 + 4 + 4 + 8 | Jetson carrier to the tray, 7 mm under the board: bolt up from under the tray (button head, the battery pad is under it), wide end of the foot on the tray, nyloc on top of the carrier. PE is stiff (1100-16000 N/mm for the 4), so this is a hard mount. Snug only: PE creeps, re-check after the first flights; over-tightening bends the carrier. Not FC-type rubber grommets: with ~1 mm of travel they bottom out and triple landing shocks |
| M3 FC soft-mount grommets (for a Ø4 hole in a 1.6 mm board, same as the Kakute's) | 4 | in the FC base's lips: the whole ESC + FC stack floats on them |
| M3 x 20 socket bolts (M3 x 22 if your ESC-FC gap is 8 mm) | 4 | stack columns, from below through the base grommets |
| M3 nylon nuts + nylon spacers | 8 + 4 | stack: nut on each base grommet, spacer ESC-FC, nut on top of each FC grommet |
| M3 x 8 bolts + washers OD 7 | 4 | FC base into the bottom plate's silver nuts at (+-25.7, +-40.45) |
| 20 mm velcro battery straps, 300 mm | 3 | battery (2), UPS (1) |
| EVA / rubber sheet 2 mm | 1 | under the UPS, on top of the battery |
| M3 x 20 socket bolts + nyloc + 2 x OD 7 washers | 16 | leg T-joints, 4 per leg |
| M3 x 25 socket bolts + plain M3 nuts | 4 + 4 | leg retaining screws, 1 per leg through the leg tube (nut in the B half's trap) |
| Rubber caps for 16 mm tube | 4 | feet |
| USB cables, straight plugs | 2 | Jetson rear ports: nothing is behind the cage since the pod moved front (2026-11-28); see `results/layout_jetson_rear.png` |
| Zip ties 2.5 mm | 10 | D430, antennas, cables |

## Leg T-joint (2026-11-27)

`layout/leg_joint.py` -> `out/layout/print/leg_joint_A.stl/.step`, `leg_joint_B.stl/.step`;
FEA `layout/leg_joint_fea.py` -> `results/leg_joint_fea.json`, sweep `results/leg_joint_sweep.json`.
Pictures: `results/leg_joint_T.png` (on the tubes), `leg_joint_print_A.png`, `leg_joint_split_face.png`.

| Item | Value |
|---|---|
| Mass | 5.5 g per half, 11.0 g per leg, 44 g for 4 legs (old splay joint + chuT cap: 26.8 g per leg) + 4 bolt sets per leg |
| Split | vertical plane through the arm axis; the leg axis lies in it, so one set of 4 bolts clamps both tubes |
| Fit | bores Ø16.0, axis 0.35 mm outside each half's split face (the arm clamps' fit): halves 0.7 mm apart when bolted, 0.4-1.0 mm with ±0.15 mm print error |
| Bore roof | flat bridge 6.6 mm wide tangent to the tube with 45 deg sides, so the arch prints without sag-induced squeeze; the tube is held on the roof and both flanks |
| Leg | crosses the arm axis at s 140 mm, 12 deg splay towards the motor, top end butts on the arm (tube top centre 9.7 mm below the arm axis); grip length 22 mm |
| Bolts | 2 over the arm (x -9 / +11 mm, 12 mm above it), 2 beside the socket's lower end; M3 x 20 + 2 x OD 7 washers + nyloc (grip 12.7 mm); 1.3 mm from the washer edge to the shell |
| Size per half | 34.4 x 50.1 x 9.3 mm; 6 mm flange on the bed (464 mm2 bed contact), 1.6 mm shells over the tubes |
| Leg retaining screw (2026-11-28) | M3 x 25 socket head across the leg, perpendicular to the split face, through both halves and the carbon tube; head on A (flat seat, 2.35 mm PETG over the tube), plain M3 nut in B's hex trap (5.8 mm across flats, 2.6 deep, 1.75 mm floor). On the leg axis 20 mm down from the arm axis = 10.1 mm below the leg tube's top end (8.4 mm of carbon from the hole edge to the tube end). Screw tip ends 2.3 mm past B's face. Even with every clamp bolt loose the leg cannot slide out |
| Tighten | like the arm clamps: until the halves stop moving on the tubes, then about a quarter turn (~0.25 N m, ~400 N per bolt); keep the gap even on both sides. Re-check after the first flights |

FEA (P2 tets, h 1 mm, PETG E 2 GPa, tubes rigid; "away" = outside a 0.8 mm skin on the bores and
1.5 mm outside the washer seats, 99.5th percentile):

| Case | von Mises | Notes |
|---|---|---|
| Bolt preload 4 x 400 N, steady | 17.6 MPa away, 22.7 incl. washer edges | above the ~10 MPa creep figure: expect the joint to settle a little, re-tighten once |
| 150 N up on one foot (7.8 N m + 31 N per joint) | 25.0 MPa (+preload 26.1), across-layer tension 4.4 | about half of PETG's ~50 MPa; layers lie in the bending plane |
| Foot pushed sideways until the joint slips | 26 MPa, socket opens 0.6 mm by the arm | the slip limits this load |

Grip at 0.25 N m (friction 0.25, PETG on smooth carbon; FEA bolt share 794 N on the arm, 806 N on the leg):
turning the joint on the arm >= 3.2 N m, i.e. about 13-18 N sideways at the foot; leg pull-out >= 400 N;
leg turning in the socket >= 3.2 N m. A straight landing puts no torque on the arm, but the grip on
the arm is about half the arm clamp's (it has all 4 bolts on one tube). If the joint turns under a hard
hand push, one wrap of PVC electrical tape (0.13 mm) on the arm under the joint fits the 0.7 mm gap.

Sweep (mass per leg / landing stress): 2.0 mm shells, 3 mm flange 9.4 g / 57 MPa; no flange
8.7 g / 53; 1.6 mm shells, 4 mm flange 8.7 g / 59; 2.0 mm shells, 6 mm flange, 14 mm reach, 5 mm
inside corners 11.9 g / 21; **1.6 mm shells, same flange 11.0 g / 23 (chosen)**. A thin flange or none
leaves the arm-leg corner too weak; the shell wall barely matters. The first try (teardrop bores
0.6 mm clear of the tube) let the tube wedge the halves open at the bore edges; the flat roof now touches the tube.

Fitting the retaining screw: bolt the joint onto the arm and the leg as usual (leg top end butted on
the arm) and tighten the 4 clamp bolts, WITHOUT the nut in B's trap (the drill would cut its thread).
Then use A's 3.4 mm screw hole as the drill guide: 3.2 mm drill straight through the leg tube and out
through B's hole (wrap the tube in tape where the drill exits so the carbon does not splinter; carbon
dust: drill wet or with a mask). The trap opens on B's outside face, so the nut goes in after drilling.
Push the M3 x 25 through from A and tighten only until snug: it is a stop, not a clamp, and squeezing
it crushes the tube. The nut cannot turn in its trap. The bosses add 0.2 g per pair (11.2 g per leg).
Picture: `results/leg_joint_pin_print.png`.

### v3: thick shells + arm screw (2026-12-12, current print files)

The 2026-11-28 PETG joints broke in most drops over ~0.5 m, into 2-4 pieces through the thin
round shells, with some cracks from a shell into a bolt boss (user, 2026-12-12). v3 is
`leg_joint.py` as it is now (the 2026-11-28 files are in git). Picture: `results/leg_joint_v3.png`
(`layout/leg_joint_render.py`).

| Item | 2026-11-28 | v3 |
|---|---|---|
| Mass per leg (A + B), PETG | 11.2 g | 19.1 g (9.5 + 9.6); limit < 20 g |
| Shell over the tubes | 1.6 mm | 3.5 mm |
| Flange on the split face | 6 mm thick, reaches 14 mm from the tube axes, inside corners R 5 | 7 mm, 15 mm, R 6 |
| Bolt bosses | 6 mm per half, M3 x 20 | 7 mm, flush with the flange, **M3 x 22** + 2 x OD 7 washers + nyloc (grip 14.7 mm); bolts 13.5 mm from the tube axes (was 12) so the washers clear the thicker shells by 1.2 mm |
| Retaining screws | 1 x M3 x 25 across the leg | 2 x **M3 x 30** socket head: across the leg (10.1 mm below its top end, as before) **and across the arm** (on the arm axis 6.5 mm inboard of the leg crossing, 4.8 mm from the sleeve's inboard end). Head on A, plain nut in B's trap, tip 4.7 mm past B's face |
| Leg top end | butts on the arm tube | unchanged |
| Arm sleeve | x -13 to +15 mm from the leg crossing | -13 to +18 mm: at +15 the leg's flange stuck out ~3 mm past the round shell and the arm channel notched it (a step at the motor end of both halves, user 2026-12-12). The inboard end must stay at -13 = the inboard top bolt pad's edge (-12 left a 1 mm ledge); `leg_joint.py` now asserts no bolt pad sticks out past either end |
| Print size per half | 34.4 x 50.1 x 9.3 mm | 35.9 x 51.8 x 11.6 (A) / 12.9 (B) mm |

FEA (PETG; 99.5th percentile von Mises; "shell" = the round shells above the flange; 40 N pushes
the foot sideways, out of the split plane):

| Case | 2026-11-28 | v3 |
|---|---|---|
| 40 N sideways, shell over the arm/leg junction | 61 MPa, 20 across the layers | 23 MPa, 7.4 across the layers |
| 150 N up on one foot, shell / rest of the body | 23 / 23 MPa | 12 / 12 MPa |
| Bolt preload 4 x 400 N, shell / body | 10 / 23 MPa | 11 / 20 MPa |
| Socket tilt at 150 N | 1.26 deg | 0.64 deg |

The old shell numbers match the breaks: 20 MPa pulling the layers apart is about what PETG layers
hold. The earlier FEA missed this. Its stats left out a 0.8 mm skin on the bores (half of a
1.6 mm shell), and it capped the sideways load at the force that makes the joint slip round the
arm (~19 N at the foot). The arm screw stops that slip, so v3 is sized for the sideways hit.
Bosses must be flush with the flange: in the sweep, bosses 1 mm proud of the flange doubled the
preload stress at the boss-to-shell corner, where some of the cracks started. Sweeps:
`results/leg_joint_sweep_20261211.json` (flange), `_20261212.json` / `_20261212b.json` /
`_20261212c.json` (shells). 4.0 mm shells: 19.8 g for ~10 % less stress, not worth it.

Why not TPU 95A: FEA of this joint with TPU's stiffness (~30 MPa against PETG's 2000) tilts the
socket ~65x more. The foot swings ~25 mm under the drone's own weight, and a 150 N landing is far
past where the model holds. The 400 N bolt preload (29 MPa) also crushes TPU, so the clamp
loosens. The joint would be a hinge. A TPU wall between the tubes would not cushion anything
either: the leg is held by the clamp and the screw, so it cannot move into the wall. The cushion
belongs at the foot (the EVA pads). If PETG still cracks, print the same files in nylon (PA) or
PC. Both are tougher than PETG and nearly as stiff.

Fitting: as before, plus the arm screw.
1. Set the joint at its final place on the arm (s 140 mm).
2. Tighten the 4 clamp bolts the usual way (snug, then ~1/4 turn), with the nuts out of B's traps.
   Over-tightening loads the boss-to-shell corners.
3. Drill both tubes through A's 3.4 mm screw holes with a 3.2 mm drill (tape where the drill
   exits, drill wet or with a mask).
4. Fit the nuts, push both M3 x 30 through from A, and tighten only snug: they are stops, not
   clamps.

`build_layout.py` and the viewer still draw the older `leg_joint_splay12` (the layout files were being
edited in another session); `leg_joint.py` checked the new joints against every `asm_*.stl`: no overlap.

## Leg foot pad (2026-11-29)

`layout/leg_pad.py` -> `out/layout/print/leg_pad_40.stl/.step` (default) and `leg_pad_50.stl/.step`,
`results/leg_pad_checks.json`; drop model `layout/leg_pad_drop.py`; picture `results/leg_pad.png`
(`layout/leg_pad_render.py`).

![pad](../real/frame/t810_quad/results/leg_pad.png)

Why: the bare legs are stiff (~110 N/mm per foot: arm, leg tube, T-joint, rubber cap in series), so on
concrete a level drop of only ~10 cm (1.4 m/s) already puts ~320 N on each foot. That is about where a
T-joint (25 MPa at 150 N in its FEA, PETG ~50 MPa) or an arm clamp (~23 N m) cracks. Survival of a
motors-off level drop on concrete, bare legs: 98 % at 5 cm, 64 % at 10 cm, 11 % at 20 cm, 0 % at 30 cm.
A foam block under each foot makes the stop longer and softer.

| Item | Value |
|---|---|
| Plug | into the leg tube (ID 14.0 assumed: measure it), 25 mm long, core 13.4 mm, 8 crush ribs to 14.5 mm: 0.10-0.40 mm squeeze with +-0.15 mm per surface, core clears by >= 0.15 mm. Tap home with a mallet |
| Collar | 20 mm across, the tube end sits on it (2.0-6.25 mm tall: the 12 deg tilt), cone onto the plate |
| Plate | 40 x 40 x 2.4 mm (or 50 x 50), level when the leg splays 12 deg; arrow on top points along the arm to the motor |
| Screw | M3 x 20-25 socket head up the plug's axis, self-tapping into the pilot hole (printed 2.2 mm, drill it to 2.5 mm: printed as-is it could be 2.2-2.8 and the thread would barely bite at 2.8), head in a 6 mm counterbore (5.7-6.3 printed, head 5.5) under the plate (the foam covers it). The plug prints standing, so a sideways scrape bends it across its layers; the screw holds it together if a layer cracks |
| Mass | 11.5 g solid (40 mm), 14.3 g (50 mm); + foam 2-6 g + screw 1 g; ~15 g per foot instead of the 4 g cap, ~+45 g in all (~-0.13 min) |
| Print | plate on the bed, no supports (28 mm2 of overhang: the counterbore's seat), PETG, plug and collar solid |
| Fit | push the 4 pads on half-way, stand the drone on a flat table so each plate turns flat, then push home and drive the screw. Glue the foam with contact cement (EVA bonds well) |
| Stance | ~33 mm taller with 30 mm foam: battery clearance 150 -> ~184 mm, CG 224 -> ~258 mm; side tip-over 30.4 deg with a 30 mm block (30.6 before) |

Foam size (`leg_pad_drop.py`: per-foot quarter mass, foam + frame springs in series, EVA curves from
Chen et al., Polymers 16 (2024) 34, x1.2-1.8 for impact rate; frame stiffness x0.4-1.2, strength
x0.8-1.65). Closed-cell EVA is stiff: 80 kg/m3 (the softest in that paper) pushes back ~130 kPa at
25 %, i.e. 325 N on a 50 x 50 mm block, over the break load before the foam has done much work. Level
drop on concrete, motors off, survival:

| Foam (EVA 80 kg/m3) | 0.2 m | 0.3 m | 0.5 m | 0.75 m | 1.0 m | 1.0 m/s landing, no marks |
|---|---|---|---|---|---|---|
| bare leg | 11 % | 0 % | 0 % | 0 % | 0 % | 0 % |
| 50 x 50 x 30 | 68 % | 32 % | 3 % | 0 % | 0 % | 0 % |
| 40 x 40 x 30 | 94 % | 72 % | 29 % | 2 % | 0 % | 5 % |
| **30 x 30 x 30** | 100 % | 99 % | 56 % | 3 % | 0 % | 95 % |
| 30 x 30 x 50 | 100 % | 100 % | 99 % | 62 % | 8 % | 100 % |
| 30 x 30 x 60 (2 x 30) | 100 % | 100 % | 99 % | 86 % | 36 % | 100 % |
| 50 x 50 x 30, foam 3x softer than EVA 80 | 100 % | 100 % | 59 % | 2 % | 0 % | 99 % |

"No marks" = peak under ~140 N per foot, where the T-joint and clamp hot spots start to whiten. A
normal 0.7 m/s landing stays under it with any block of 30 x 30 or 40 x 40.

- Footprint, not just thickness: the block must be small enough that the foam crushes at a force under
  the break. For an unknown foam, press a 50 x 50 x 30 piece to 15 mm on a bathroom scale and run
  `python3 layout/leg_pad_drop.py --f50 <kg> --side 50 --t 30`: it prints the table for smaller cuts.
  80 kg/m3 EVA reads ~52 kg; aim for a footprint where the scale would read ~15 kg (30 x 30 for that foam).
- Thickness buys height: 30 -> 50 mm takes the safe drop from ~0.3 to ~0.5 m. A 30 mm cube is stable; a
  30 x 30 x 60 column may fold sideways on a drifting landing (not modelled).
- EVA springs back, so the drone bounces a little; that does not change the peak force.
- Not modelled: drifting landings (sideways scrape), grass (it already helps, see journal 2026-11-29),
  the foam's real rate stiffening (the paper's rate data stops at 0.4 /s).

## Crash loads on the Jetson (2026-11-30)

`layout/crash_jetson.py` -> `results/crash_jetson.json` (~1 min). Each crash case gives a half-sine
deceleration pulse at the tray (same frame numbers as `leg_pad_drop.py`: legs 109 N/mm per foot, break
~300 N; when the legs break the drone falls the last 150 mm onto the battery, pack + tray 300-1500 N/mm).
That pulse goes through the Jetson's mount (330 g): the PE feet as built, compared with FC-type grommets
and a long-travel isolator. Rating: Jetson Nano module 140 G, 2 ms half sine,
non-operating (data sheet DA-09366-001); our pulses are 3-20 ms, harsher for the same peak, and the dev
kit's carrier, plugs and microSD have no rating. Jetson peak g, median (90th percentile):

| Case | Tray | Pulse | Frame part breaks | FC-type grommets | **PE feet (as built)** | 8 mm isolator |
|---|---|---|---|---|---|---|
| landing, 0.7 m/s (normal autoland) | 21 g | 11 ms | 0 % | 73 (101) | 21 (26) | 18 (68) |
| landing, 1.0 m/s | 29 g | 11 ms | 1 % | 105 (141) | 30 (37) | 143 (196) |
| landing, 1.5 m/s | 49 g | 10 ms | 44 % | 171 (317) | 50 (118) | 317 (482) |
| drop 0.2 m, bare legs, concrete | 90 g | 7 ms | 87 % | 267 (384) | 96 (149) | 441 (597) |
| drop 0.5 m, bare legs, concrete | 149 g | 7 ms | 100 % | 387 (528) | 159 (231) | 663 (878) |
| drop 1 m, bare legs, concrete | 207 g | 7 ms | 100 % | 489 (670) | 220 (317) | 872 (1133) |
| drop 2 m, bare legs, concrete | 294 g | 7 ms | 100 % | 630 (889) | 314 (467) | 1137 (1469) |
| drop 5 m, bare legs, concrete | 462 g | 7 ms | 100 % | 888 (1272) | 494 (721) | 1512 (1994) |
| drop 0.3 m, EVA pads 30 mm | 32 g | 18 ms | 1 % | 95 (123) | 32 (35) | 230 (290) |
| drop 0.5 m, EVA pads 30 mm | 46 g | 17 ms | 42 % | 141 (294) | 47 (104) | 313 (439) |
| drop 1 m, EVA pads 30 mm | 117 g | 7 ms | 100 % | 325 (478) | 124 (203) | 557 (785) |
| drop 2 m, EVA pads 30 mm | 223 g | 7 ms | 100 % | 513 (713) | 238 (348) | 906 (1190) |
| drop 1 m, soft wet lawn | 35 g | 13 ms | 0 % | 119 (172) | 36 (51) | 239 (313) |
| drop 2 m, soft wet lawn | 35 g | 19 ms | 0 % | 102 (154) | 36 (50) | 256 (352) |
| drop 5 m, soft wet lawn | 49 g | 20 ms | 45 % | 128 (519) | 49 (237) | 319 (911) |
| wall, motor first, 0.5 m/s | 7 g | 11 ms | 0 % | 11 (17) | 7 (8) | 6 (6) |
| wall, motor first, 1 m/s | 13 g | 4 ms | 77 % | 10 (46) | 15 (20) | 4 (12) |
| wall, motor first, 2 m/s | 14 g | 3 ms | 100 % | 10 (113) | 19 (64) | 4 (13) |
| wall, motor first, 4 m/s | 327 g | 3 ms | 100 % | 717 (856) | 390 (547) | 876 (1117) |
| post into the D430, 0.5 m/s | 12 g | 3 ms | 100 % | 8 (11) | 15 (20) | 3 (4) |
| post into the D430, 1 m/s | 12 g | 3 ms | 100 % | 8 (11) | 15 (20) | 3 (4) |
| post into the D430, 2 m/s | 56 g | 3 ms | 100 % | 123 (242) | 68 (126) | 15 (158) |
| post, 40 mm foam bumper, 2 m/s | 8 g | 25 ms | 0 % | 12 (25) | 8 (9) | 11 (12) |
| tip-over after landing | 5 g | 6 ms | 83 % | 5 (6) | 5 (6) | 2 (3) |

- "Frame part breaks" = share of cases where the first structural part gives way: the leg T-joint in
  landings and drops, the arm clamp in wall hits and tip-overs, the D430 cradle when a post hits it. The
  carbon tubes and plates, and the FR4 tray, are far from failing in all of these.
- The grommets make it worse. 4 FC-stack grommets (built for a 10 g FC) under 330 g give 40-80 Hz with
  only ~1 mm of free travel. A landing pulse is 10-18 ms long, so the board swings through that travel and
  slams onto the squashed rubber: ~3x the tray's peak. Every normal 0.7 m/s landing on concrete puts
  ~70 g on the Jetson (vs ~22 g hard-mounted), and a 1 m/s landing reaches ~110 g. Only short knocks
  (3 ms: arm or cradle hits) are softened by them.
- A long-travel isolator (20-28 Hz, 8 mm) is worse still for landings: it needs more travel than 8 mm
  at these pulse lengths. Only a short sharp hit (post at 2 m/s) favours it.
- Hard-mounted (the PE feet), the Jetson sees about the tray's g: under ~50 g in every case where the frame survives
  (landings to 1.5 m/s, pads to 0.5 m, lawn to 2 m, wall hits that only fold an arm). It goes past
  140 G when the legs give way and the battery hits the ground (bare legs from ~0.5 m, pads from ~1 m)
  or the cage front hits a wall (~4 m/s). In those the LiPo under the tray is the crush zone: a fire risk
  before the Jetson is the problem.
- As built (user, 2026-11-30): 4 PE feet 13/10 x 7 mm on M3 bolts. PE (E 20-300 MPa even for a soft
  grade) makes 1100-16000 N/mm for the 4, 290-1100 Hz: the Jetson follows the tray, like a hard mount
  (the column above). Keep them.
- Vibration does not need the grommets: the Jetson has no IMU, and its rating is 5 G RMS 10-500 Hz;
  the cage FEA already treats the payload as rigidly attached.
- Not modelled: the dev kit's own parts (heatsink + module ~100 g on the SO-DIMM latches: ~70 N at 70 g),
  cable whip on the USB plugs, the second impact after a bounce.

## Build order

1. Measure the parts marked "measure" below; if one is off, change it in `layout/layout.py` and
   rebuild before printing.
2. Print one side wall and one leg joint pair (A + B) first. Check the wall's 6 holes land on the
   bottom plate's lobe holes and the joint halves stay 0.4-1.0 mm apart on the arm and leg tubes.
3. Put the 12 standoffs between the plates (top-plate bolts first, loosely). Turn the frame
   upside down. Bolt the four walls to the bottom plate (middle wall: 2 bolts; front: 4; each
   side: 6), the bolts at the standoff points going into the standoffs; 4 x M3 x 8 into the 4 centre
   standoffs from below. Tighten the top-plate
   bolts last. Drop M3 nuts into the 12 side slots of the wall feet.
3a. FC base (before the 4 centre standoffs at (+-15.9, +-34.55), or take those out for a moment):
   on the bench, push a grommet into each lip, an M3 x 20 bolt up through it from below and a
   nylon nut on top, snug, the grommet not bulging. Lay the base on the bottom plate, standoffs
   through the 4 big holes, 4 x M3 x 8 + washer into the silver nuts. Then the stack from above:
   ESC (arrow forward), spacers, FC on its own grommets, nylon nuts. Leave slack loops in the
   battery and motor wires: a tight wire bypasses the rubber.
4. On the tray (bench): UPS frame, the Jetson on its 4 PE feet (ports to the rear), battery straps
   through their slots, UPS strap. Plug the Jetson's cables now (straight plugs at the rear, cables turned left into the left channel: `results/layout_jetson_top.png`).
5. Offer the tray up under the walls: 15 button-head bolts from below.
6. D430: set it against the cradle's back wall between the lips, 2 x M3 x 6 + washer into the camera's back threads (D435 pattern, 45 mm apart) through the access holes
   in the front wall (or 2 zip ties through the slots at x +-37, round the camera body), USB cable along the left wall to
   the Jetson.
7. Lidar mast on the top plate (4 x M3 x 10 from above), then the lidar: a nut into each pad's channel, the bolts down
   through the ears. GPS frame: nuts into its 4 bosses, set it on the holes, 4 x M3 x 6 up from between the plates;
   GPS on VHB, arrow forward, plug under the front edge, cable down through the frame into the plate's rear slot.
8. Legs: move the joints to 140 mm from the plate centre along each arm (85 mm past the arm
   tube's inner end); splayed joints with the arrow to the motor.
9. Weigh the drone, balance it on two fingers under the arm line and slide the battery until it
   hangs level. Write the measured masses into `layout.py` and re-run `layout_checks.py`.

## FC stack mount (2026-11-27)

`out/layout/print/fc_mount.stl` (+ `.step`; in the frame: `out/layout/fc_mount_asm.step`), made by
`layout/fc_mount.py`, checks in `results/fc_mount_checks.json`, pictures `results/fc_mount_*.png`.
For the Kakute H7 v1.5 (35 x 35 mm, 30.5 mm pattern, Ø4 holes for M3 grommets, 8 g) on any 30.5 mm
4-in-1 ESC up to 46 x 46 mm.

![fc mount](../real/frame/t810_quad/results/fc_mount_iso.png)

- The bottom plate has a ~50 x 55 mm octagon hole under the stack, so there is nothing to bolt a
  30.5 mm pattern to. The base is a ladder over the hole: 2 rails, 2 cross beams, a post under each
  stack hole, and a 6 mm keel under the rails and beams where they cross the hole (z -18.5). The
  middle wall's 8 mm flange crosses the hole flush with the plate underside, so the two rail keels
  stop for |y| < 5.5 mm and end 0.5 mm above it there (until 2026-11-30 they ran through it by 4 mm).
- Held by 4 x M3 into the bottom plate's silver nuts at (+-25.7, +-40.45), which nothing else
  uses. Its feet wrap round the 4 centre standoffs at (+-15.9, +-34.55) with 7.6 mm holes, so the
  standoffs keep the plate-to-plate preload and no plastic sits in that bolt joint. 1.9 mm from the
  nearest arm clamp; 88 % of the foot area sits on carbon.
- Soft mount for the whole stack: each post ends in a 1.6 mm lip with a 4.0 mm hole, like the
  Kakute's own board, so the same M3 grommet fits. The bolt comes up from below through the
  grommet and carries ESC and FC. ESC and FC float together; the base touches no board. The FC
  keeps its own grommets too. To hard-mount instead (if the log shows the stack rocking), put a
  plain M3 nut on each lip: nothing to reprint.
- The 4 bolts stay in the base, so the stack comes off from above.

Heights (plate frame, 6 mm ESC-FC gap): lip top -8.5, ESC bottom -4.6 (2.4 mm over the base after
1.5 mm of parts under the ESC), FC bottom +3.0, top nuts +8.5, top plate +12.5. ESC-FC gap 5 / 6 /
8 mm -> bolt M3 x 20 / 20 / 22, 5 / 4 / 2 mm left under the top plate. The board edge (46 mm ESC)
stays 6.9 mm from the standoffs with the stack moved 1.5 mm on the rubber.

Fits, sized for the printer's +-0.15 mm and the plates' +-0.3 mm hole error (all pass):

| Fit | Model | Printed | Needs |
|---|---|---|---|
| Grommet in the lip hole | 4.0 | 3.85-4.15 | rubber waist 4.0, takes +-0.3 |
| Lip in the grommet groove | 1.6 | 1.45-1.75 | groove 1.6, takes +-0.3 |
| Hold-down bolt hole | 4.2 | 4.05-4.35 | 0.5 mm radial play >= plate 0.3 + print 0.15; OD 7 washer covers it |
| Standoff hole | 7.6 | 7.45-7.75 | hex corners 6.35: 0.55 mm radial play |
| Silver-nut flange recess | 6.4 x 1.2 | 6.25-6.55 | flange ~5.0 on either face |
| Pocket round the bolt head | 9.0 | 8.85-9.15 | head 5.5 + 1.5 mm travel each way |

Every other clearance is 1.9 mm or more, ten times the print error.

FEA (`layout/fc_mount_fea.py`, P2 tets h 2 mm, PETG E 2 GPa, 50 g stack lumped on the lips, i.e.
the hard-mount case, where the base's own modes would reach the IMU): first mode 230 Hz with only
the 4 bolted pads held, 540 Hz with the rails also resting on the carbon (as built: the hold-down
bolts press them on). Both are above full-throttle once-per-rev (169 Hz). At a 10 g landing the
PETG sees 1.6 MPa peak (creep limit ~10 MPa), 0.05 mm deflection. (Re-run 2026-11-30 with the keels
stopped at the middle wall; before: 259 / 556 Hz, 1.4 MPa.) With grommets the stack's
mode is set by the rubber (stiffness unknown, likely 100-300 Hz): check the first hover log's gyro
FFT, and hard-mount if a peak sits on 1P.

## Lidar mast and GPS mount (2026-11-29)

`layout/top_mounts.py` (parts, checks: `results/top_mounts_checks.json`), `layout/top_mounts_fea.py` (FEA:
`results/top_mounts_fea.json`), pictures `results/top_mounts_*.png`. From the user's measured S2 Pro (disc 71.6 mm,
22.8 mm tall, 3 ears) and the iFlight BLITZ M10 GPS V2 (25 x 25 x 11 mm, 16 g).

![mounts](../real/frame/t810_quad/results/top_mounts_asm.png)

| | Lidar mast | GPS frame |
|---|---|---|
| Mass | 16.1 g (first tube + fins design: 26.2 g; old mast + plate 26 g) | 5.8 g (first hollow column: 9.3 g; old pedestal 14 g) |
| Shape | truss: 2 side webs (1.2 mm, windowed) with a 5 mm rod as each front leg, 2 rear struts 5 mm to the rear pad, 2 crossed front struts 4.5 mm, slotted pads | 4 legs 3 mm, one diagonal per face 2.6 mm (X front, V back), 2.5 mm ledge ring with corner walls |
| Bolts | 4 x M3 x 10 from above into the centre spacers (a hex key reaches each one past the pads); 3 ear bolts into nuts slid into the pads | 4 x M3 x 6 from below into nuts pressed into the bosses, holes (+-15.9, -98.5) and (+-15.9, -71.45) |
| Lowest mode, FEA, bolts only held | 225 Hz sideways, 249 fore-aft, 374 vertical | 426 Hz fore-aft, 514 sideways, 702 vertical |
| Same, base bars also resting on the plate | 264 Hz sideways, 281 fore-aft, 441 vertical | 427 / 514 / 700 Hz |
| 10 g in any direction | bolts only: max 13.4 MPa (one local peak at a joint), 99.5 % of the part under 0.9 MPa, 0.06 mm; on the plate: max 3.9 MPa | max 1.0 MPa |

- Targets: first mode >= 230 Hz in FEA (bonded joints; real bolted ones run ~10-20 % lower) so it stays above
  full-throttle once-per-rev (~169 Hz); <= 10 MPa at 10 g. The mast's 225 Hz is the bolts-only worst case; with the
  base bars resting on the plate (as bolted) it is 264 Hz. The real one sits between, likely ~210-250 Hz. 10 g is a hard knock, not a steady load: PETG yields at ~50 MPa.
- The weak mode is the lidar rocking sideways. Its ears are 40 mm apart at the front and the third sits on the axis,
  so only the two front pads' vertical stiffness holds the rocking. Version 2 (4 / 3.5 mm struts, webs without
  rods, 12.0 g) came out at 163 Hz; the 5 mm front-leg rods and thicker struts took it to 225 Hz for +4 g. Thicker
  struts elsewhere help little (truss model: rear + crossed struts 4 -> 6 mm only +22 %).
- A plain 6-strut hexapod was tried first: fore-aft 26-44 Hz, because every strut leans the same way in y. The side
  diagonals that fix it run 54 deg from vertical, too flat to print as rods, so they are vertical webs whose windows
  have 45 deg roofs.
- GPS: on 2 bolts (one line) the frame rocked fore-aft at 129 Hz; the 2 free holes 27 mm in front make it a wide
  pyramid (426 Hz with the 3.5 / 3 mm struts at 517 Hz first; thinned to 3 / 2.6 mm).
- Lidar placement: axis 10 mm behind the plate centre, motor tab forward: the front ears sit beside the front mast
  bolts instead of over them, and the motor's magnet is 132 mm from the GPS compass (sideways: 109 mm, 2x the
  field). Scan plane z 74.5 (60 mm over the top plate): 0 of 720 bearings blocked; the GPS top is 8.5 mm under it
  (6.6 deg below the beam) and the lidar hides 0.4 % of its sky above 15 deg.
- Unknowns that change the parts: the ear hole positions (from a photo, +-2.5 mm: the pad slots cover that; print
  `lidar_fit_ring.stl` first), the scan window height above the ears (7 mm assumed), the lidar mass (70 g assumed).
  Edit `layout/layout.py`, re-run `top_mounts.py`, `build_layout.py`, `layout_checks.py`.
- Calibrate the compass with the lidar spinning (its motor current and magnet are a fixed offset).

## PB04 flow board case (2026-11-28)

A 1.4 g printed case for the PB04 board (PAA3905E1-Q flow plus dToF, 0.02-6 m, 20 x 14 mm, UART
115200). It is taped to the belly-camera case with double-sided tape. Script `layout/pb04_mount.py`,
pictures `layout/pb04_mount_render.py` -> `results/pb04_mount.png`, checks in
`results/pb04_mount_checks.json`. The board sizes came from the seller's pictures (+-0.2 mm); on
2026-11-30 they were checked against the datasheet (`PB04 光流+TOF 规格书 V1.1.5`, section 7.1): 20 x 14 x
9.1 mm, holes 1.6 mm with a 2.2 mm pad (the photos had suggested 1.8 mm), 1.3 mm from each edge. The
datasheet's flow and dToF footprints sit 1.5 mm and 5.3 mm off centre, within 0.6 mm of the model's
lens and dToF positions.

![pb04](../real/frame/t810_quad/results/pb04_mount.png)

| | |
|---|---|
| Size | 23.0 x 17.0 x 11.4 mm. The roof is the tape face, so the lens points down |
| Board | hangs 3.6 mm under the roof, which clears the 3.0 mm JST-SH connector. Four 2.8 mm corner bosses touch only the ring round each 1.6 mm hole |
| Fixing | `print/pb04_mount_pin.stl`: 1.25 mm pins (1.45 until 2026-11-30, too fat for the 1.6 mm hole), 2.6 mm proud. Heat-stake the tips (iron ~220 C, 1 s) or add a drop of CA. `print/pb04_mount_screw.stl`: 1.1 mm pilots, 4.4 mm deep, for 4 x M1.4 x 5-6 self-tapping screws from below (M1.6 does not pass a 1.6 mm hole) |
| Underside | fully open. Two long-side skirts end 0.5 mm below the lens, so a flat surface hits plastic first. They are >= 3 mm outside the flow cone (42 deg) and the dToF cones (21 +-3 deg) |
| Cable | a 9.2 mm slot at both ends, level with the connector. The board fits either way round |
| Print | roof down, no supports, 0.12-0.16 mm layers, 100 % infill, black PETG (less stray 940 nm light) |

Before printing, measure the PCB thickness (1.0-1.6 mm all fit; the datasheet does not give it) and the
connector height (3.0 mm or less).

From the datasheet: 3.7-5.5 V (5 V typical), 36 mA, UART 115200 on a 4-pin 1.0 mm connector (TX, RX,
VCC, GND). The MAVLink PX4 mode sends OPTICAL_FLOW_RAD with the gyro fields NaN (no gyro, like the
MTF-01P), quality only 0 or 245, and DISTANCE_SENSOR 2-500 cm facing down (orientation 25). For
ArduPilot and PX4 the board's forward is the end away from the two dToF windows (section 6.2);
`<Angle:0|90|180|270>` over the UART turns it. On PX4, set `SENS_FLOW_ROT` and `EKF2_OF_POS_*` for the
yaw and position it ends up at.

## Wiring

- Battery XT60 goes up the right side, through the bottom plate's side slot (x 68-86 mm, y +-15 mm),
  which the right wall's flange leaves open, to the ESC between the plates.
- UPS input from the 4S via its own regulator (depends on the UPS model); UPS 5 V to the Jetson
  barrel jack (J48 jumper on) or the 40-pin 5 V pins.
- Lidar: 5 V buck on the outside of the right wall; TX to Jetson pin 10, M-C to pin 33, GND wire
  twisted with TX ([lidar.md](lidar.md)). Cable down through the top plate's centre hole and the
  bottom plate's centre opening.
- D430 USB to a Jetson USB 3 port. FC to the Jetson as now. GPS cable down to the FC between the
  plates.
- wfb radio outside the left wall, antennas down along the rear legs; RX antennas on the front legs.

## Strength and vibration

`layout/cage_fea.py`: one P2 tet mesh of bottom plate + 4 walls + tray (+ top plate + 12 spacers
in the "spacers" variant), bonded where they touch (the real joints are bolted: this is the
stiff side). Carbon 50 GPa, PETG 2 GPa, FR4 18 GPa. Plates held where the arm clamps grip them.
Payload (Jetson, UPS, battery, D430, radio, buck: 1365 g) as mass on the nodes it touches
(translation only, so the battery's rocking 19 mm under the tray is left out and real frequencies
are somewhat lower). Frequency = Rayleigh quotient of each static deflection shape: the fundamental
mode that moves that way.

Rotor excitation, 10x4.5 at 3.05 kg: once-per-rev ~115 Hz at hover, ~73 Hz in descent, ~165 Hz at
full thrust; blade pass twice that (~230 Hz at hover). Target: cage modes above ~165 Hz.

| Variant | Vertical (10 g landing) | Side x (5 g) | Fore-aft y (5 g) | PETG peak / 99.5 % |
|---|---|---|---|---|
| Bottom plate only, 2 mm tray | 98 Hz | 140 Hz | 188 Hz | 7.5 / 2.2 MPa |
| + 12 plate spacers | 99 Hz | 150 Hz | 197 Hz | 5.3 / 2.1 MPa |
| 4 mm glued tray, no spacers | 159 Hz | 142 Hz | 190 Hz | 7.1 / 1.6 MPa |
| 2 mm tray + aluminium angle, no spacers | 142 Hz | 146 Hz | 187 Hz | 10.8 / 2.0 MPa |
| 2 mm tray + angle + spacers | 172 Hz | 164 Hz | 203 Hz | 4.6 / 1.7 MPa |
| + rear gussets on the side walls (first walls, windows) | 175 Hz | 190 Hz | 208 Hz | 3.2 / 1.7 MPa |
| X-braced truss walls, 2.4 mm webs, light feet (116 g of walls vs 142), with the angle | 187 Hz | 232 Hz | 264 Hz | 5.5 / 1.1 MPa |
| **Same, no angle: bare 2 mm tray (built design since 2026-11-29)** | **189.5 Hz** | **220 Hz** | **264 Hz** | **6.6 / 1.3 MPa** |

- With the first walls the weak spot was the tray's free rear edge: one 2 mm FR4 sheet spanning
  140 mm between the side-wall feet, with the Jetson and half the battery on it. The angle turned
  that edge into a beam; the spacers make the plates carry the cage as one sandwich; the gussets
  brace the rear bay, which has no cross wall because the Jetson's ports face that way.
- With the truss walls the rear edge no longer needs the angle (2026-11-29,
  `results/cage_fea_spacers_truss_noangle.json`): vertical 189.5 Hz without it vs 187 with it
  (the angle's 17 g cancels what it adds), side 220 vs 232 Hz, fore-aft 264 both. The largest
  landing deflection (0.12 mm) now sits under the UPS, not at the rear edge. Lowest margin:
  vertical, ~25 Hz above full-thrust once-per-rev (~165 Hz). Real joints are bolted, so expect
  somewhat lower; if a flight log shows a peak at 150-190 Hz, the 4 mm glued tray or the angle
  (`TRAY_STIFFENER`) is the fix.
- Strength is not the issue: PETG stays well under its ~10 MPa creep limit even at 10 g, FR4 and
  carbon are far below theirs.
- With the first (windowed) walls fore-aft was 208 Hz, ~10 % under hover blade pass (~230 Hz); the truss walls put it at 264 Hz. If the Jetson or the D430 shows a
  vibration peak there in flight logs, that is the mode to stiffen (the front wall's flange).
- Not modelled: bolts (everything bonded), the battery and the UPS as stiff boxes (they help), the
  battery's rocking 19 mm under the tray (it lowers the vertical mode a little).

## Wall weight (2026-11-27)

`WALL_STYLE = 'truss'` in layout.py. Same walls, same bolt points, 25.7 g less print, and stiffer
(table above, `results/cage_fea_spacers_truss.json`):

| Wall | First design | Truss | What changed |
|---|---|---|---|
| Front | 45.9 g | 35.1 g | D430 cradle shelves cut to 6 mm lips (camera held by its 2 screws or 2 zip ties) |
| Middle | 29.6 g | 21.5 g | X-braced 2.4 mm web; bolted at its 2 ends only (the X flange to the 4 centre gold nuts went) |
| Side (each) | 33.0 g | 29.7 g | X-braced 2.4 mm web, solid under the rear clamp-nut notch; feet = block + 2 ribs |
| Total | 141.6 g | 115.9 g | AUW 3046 -> 3021 g |

- Why stiffer while lighter: a window in a web turns it into a frame that bends; a diagonal
  turns it into a truss that carries shear in tension and compression.
- Every window is cut back to the 45 deg cone above its lowest point, so printed flange-down no
  window has a flat ceiling (the tray-side triangle of each X becomes a diamond).
- PETG peak 5.5 MPa at 5 g sideways, at one strut corner (99.5 % of the PETG under 1.1 MPa):
  under the ~10 MPa creep limit.
- Not tried: 2.0 mm webs (about 5 g more); the walls are no longer the soft part.
- Dropped: aluminium standoffs instead of the side and middle walls (the user does not use them;
  still buildable with `CAGE_MOUNT = 'standoffs'`, journal 2026-11-27).
- Walls-only print package: `out/layout/cage_walls_print.zip` (4 STLs + README with bolts and
  settings), made and checked by `layout/pack_walls.py`: watertight single bodies, flat on the bed,
  no floating islands in 0.2 mm layers, every bolt hole open and on a plate hole
  (`results/cage_walls_check.json`, 2026-11-27: all 4 pass).
- Fits for the user's +-0.15 mm printer: every wall bolt hole is 4.2 mm (was 3.4: only 0.13 mm
  radial play at -0.15, less than the 0.3 mm plate / hand-drilled tray hole error, so a 6-bolt side
  wall could jam). Washer OD 7 under every head and nut. Nut slots 5.9 x 2.8, nut-flange recesses
  7.0, D430 lip gap 25.6: all pass at both ends (table in cage_walls_check.json).
- Print profile (README in the zip): PETG, 0.4 nozzle, 0.2 mm layers, 4 perimeters (webs, flanges
  and ribs come out solid), 5 top / 5 bottom layers, 30 % gyroid, no supports, slicer hole
  compensation off.

## Optimization ideas, ranked (2026-11-27)

Flight time model in `layout_checks.py`: momentum theory with figure of merit x motor/ESC
efficiency = 0.43, fitted to a real flight (PX4 log `kakute_20261126_sess117`: 1.3-1.5 kg per the
user, 10x4.5 props, 170 W in hover at 16 V), 15 W avionics, battery 4S 5000 mAh (est.) x 0.8
usable. Full build (3046 g): **~554 W, ~6.4 min (5.8-7.1 min for a 1.3-1.5 kg calibration flight)**. Max thrust
from the same flight: ~15.3 N per motor (hover command 0.335 with thrust ~ 0.5 c + 0.5 c^2;
14.2-16.4 N), so the older 16 N was a little high.

| Idea | Effect | Status |
|---|---|---|
| 25 mm aluminium spacers between the plates at 12 wall bolt points | with the angle and the first walls: vertical 142 -> 172 Hz, side 146 -> 164 Hz; keep them (the no-angle case was only run with them) | in the design (12 x M3 F-F 25 mm, ~12 g) |
| Aluminium angle under the tray's rear edge (vs a second glued FR4 sheet) | vertical 99 -> 172 Hz with spacers and the first walls; with the truss walls it adds nothing (187 vs 189.5 Hz without) | dropped 2026-11-29 (-17 g) |
| Corner gussets at the side walls' rear ends | side mode 164 -> 190 Hz for 2 x 3 g | in the design |
| Battery 4S 6200 mAh (the contest doc's pack) instead of 5000 | +24 % energy for ~+100 g: 6.4 -> 7.6 min | tray slots now at x +-28 mm, fit packs 46-50 mm wide |
| Weigh the UPS; replace it if it is 300+ g | every 100 g less = +0.32 min | ask: what is the UPS for (battery swaps without a Jetson reboot?) |
| 11" or 12" props | -9 % / -16 % hover power, they fit (tip gap 124 / 98 mm, D430 view still clear) | **not recommended**: once-per-rev at hover moves to 92 Hz (11") / 77 Hz (12"), onto the arm's first mode (88.5 Hz with legs). Stiffer arms first |
| Legs at 140 mm instead of ~180 | arm mode 88.5 Hz vs 83.9 (91.2 without legs) | in the design |
| Legs cut to 220 mm | tip 33.8 vs 31.0 deg, -4 g | optional |
| Aluminium M3 x 52 hex standoffs instead of the side + middle walls (8: (+-57.27, 0), (+-84.6, +-25.25), rear pair on the clamp bolts (+-73.19, -56.21)) | about -68 g; sway like the walls, lowest tray mode -10 % (66 vs 73 Hz in layout/standoff_cage.py). Brass: only -10 to -28 g. Without the rear pair the rear of the tray drops to 32 Hz | dropped 2026-11-27: the user does not use cage standoffs (the truss walls are lighter than first thought and stiffer). `CAGE_MOUNT = 'standoffs'` still builds it. Journal 2026-11-27 |
| Thinner walls | PETG peaks at 3.2 MPa, but the walls set the side/fore-aft modes: thinning lowers them | not taken |

Calibration flight: `kakute_20261126_sess117` (log100 + log101), the light drone (FC, ESC, motors,
flow, 3300 mAh pack, no Jetson; 1.3-1.5 kg per the user): 10.5-10.8 A at 15.9-16.1 V = 170 W in
hover, hover thrust estimate 0.333-0.341. No ESC rpm telemetry (PWM), so max thrust rests on the
thrust-curve assumption. A 2-minute check that would pin it: one motor + prop on a kitchen scale
at full throttle (props off the other motors).

## What changes in software

The camera, lidar, flow sensor and GPS sit somewhere new relative to the FC IMU, so these need
setting once the drone is built (FC parameters: only when you choose to change them):

| Where | What | Value from the model |
|---|---|---|
| OpenVINS config | camera-IMU extrinsic | D430 centre 109 mm forward, 40 mm below the arm plane, pitched 12 deg down, relative to the plate centre. Re-run Kalibr on the drone (`real/kalibr`): the bench calibration does not apply |
| `real/jetson/ydlidar_s2.py` | `mount_y`, `mount_z`, `mount_yaw` | axis 10 mm behind the plate centre, scan plane 74.5 mm above the arm axis (add the FC IMU's own height if base_link is the IMU); yaw from where the S2 Pro's 0 deg points with the motor tab forward |
| PX4 | `EKF2_OF_POS_X/Y/Z`, `EKF2_RNG_POS_X/Y/Z` | the built drone has the pod 12 cm in front of the FC, 4 cm below: x +0.12, z +0.04 m, `SENS_FLOW_ROT 4` (set 2026-11-28, docs/kakute-h7.md). Under the tray (this layout) it becomes about x +0.105, z +0.10 m: re-set when the pod moves there |
| PX4 | `EKF2_GPS_POS_X/Z` | x -0.096 m, z -0.064 m (above) |
| Sim models | mass, inertia, max thrust | 3.14 kg, Ixx 0.0374, Iyy 0.0328, Izz 0.0555 kg m2, ~15.3 N per motor (the contest sim uses 16 N) |

## D430 tilt (2026-11-28)

Question: should the camera tilt up, so that it looks ahead when the drone pitches nose-down in
forward flight? No. The props set the tilt, not the flight pitch: they are bolted to the same body
and tilt with it, so a camera tilted up to cancel the cruise pitch sees them all the time.

Props in the image at 640x480 (79 x 63 deg, the stream VIO and depth use), centre y 109, z -40:

| Tilt down | 5 mm coning | 10 mm | 15 mm |
|---|---|---|---|
| 0 deg | 3.3 % | | |
| 5 deg | 1.2 % | | |
| 9 deg | 0.03 % | | |
| 10 deg | 0 % | 0.05 % | 0.28 % |
| 11 deg | 0 % | 0 % | 0.07 % |
| 12 deg | 0 % | 0 % | 0 % |

The old 10 deg was picked with the 848x480 field of view (58 deg tall) and flat props; at 640x480
the image is 63 deg tall and the prop tips reach its top corners once they cone up under the
3.1 kg hover (7.7 N per prop). 12 deg clears 15 mm of coning and +-1 deg of print or assembly error.

Forward-flight pitch, rotor-drag model tan(pitch) = k v / g. The Kakute logs only reach 1 m/s
(about 2.3 deg at 0.75 m/s, k ~0.5 /s); body drag of the cage is under 1 deg at 4 m/s. With k 0.5,
camera at 12 deg, half field 31.6 deg:

| Flight | Body pitch | Top view edge | Bottom view edge |
|---|---|---|---|
| Hover | 0 deg | +19.6 deg | -43.6 deg (floor from 1.0 m ahead at 1 m height) |
| 3 m/s cruise | 8.7 deg nose-down | +10.9 deg | -52.3 deg |
| 4 m/s cruise | 11.5 deg | +8.1 deg | -55.1 deg |
| accelerating 2.5 m/s2 at 4 m/s | ~26 deg | -6 deg (short) | |
| braking 2.5 m/s2 at 4 m/s | ~3 deg nose-up | +22 deg | |

At contest speed the top edge stays above the horizon, so anything at flight height inside the
6 m depth range is in view, and walls and posts that reach the ground are always in view (the
floor shows from about 1 m ahead). The horizon drops out only while accelerating hard at the start
of a leg; braking, when the drone needs to see ahead, tips the camera up. 12 deg costs 2 deg of the
top edge against 10 deg. More tilt (15-20 deg) would show more floor for VIO but put the top edge
near the horizon at 4-5 m/s.

Contest sim at 12 deg (2026-11-29, batch 10, `sim/ap/cases_p2p_tilt.txt`, 10 seeds each way, camera
kept at the sim's spot 0.14 m ahead and 0.10 m up): through the buildings, gates and tunnel the tilt
changes nothing (estimate error mean 0.21 vs 0.20 m level, closest 0.40 vs 0.41 m, depth matches 98
vs 97 per course). Both sets fail T6 on the straight return leg, which has nothing to do with the
camera (docs/competition-p2p.md, "Straight return breaks T6"). The sim's camera is 87 x 56 deg with
no prop blades in the image.

## Why this layout

- Gemini's 4-layer stack (`~/.gemini/antigravity/brain/c255c224-.../drone_4layer_design_report.md`)
  put the Jetson, UPS and D430 on a soft deck on top, a cover and roll-bumpers above that,
  telescoping friction-slip legs and CNC clamps: 290 g of extra parts, many of them hard to make,
  and the payload high up in the prop plane. Its drop numbers come from a lumped ODE model.
- Here the heavy kit hangs under the plates in one cage: CG 31 mm below the arm axis, the Jetson in
  the middle of the drone, the battery as the lowest heavy item, and one short mast on top for the
  lidar, which needs the clear ring anyway.
- The cage is bolted rigid, not soft-mounted: 1.3 kg on rubber would rock at a few tens of Hz and
  shake the frame. The Jetson sits on 4 stiff PE feet (as built), effectively hard-mounted: FC-type grommets
  with ~1 mm of travel would bottom out in a landing and triple the shock ("Crash loads on the Jetson").
- The D430 is on the front wall, not on the soft parts, so the camera-IMU transform holds. Low and
  tilted keeps the props out of its view and shows more floor texture for VIO.
- Legs: moving the joints in to 140 mm puts them just outside the arm clamps' collar (s 117) and
  inside the prop discs (which start at s 158), so the arm lever on the clamps is shorter. Vertical
  legs there would only give 23 deg against tipping; the 12 deg splay brings back 31 deg without
  cutting the tubes.

## Measure before printing

Each of these is a guess in `layout/layout.py`; fix it there and re-run
`build_layout.py` + `layout_checks.py`:

- Jetson carrier hole pattern (model 86 x 58 mm) and height with heatsink + fan (29 mm). The mount is stiff: mark the tray holes through the carrier.
- UPS: exact size and where its cables leave; mass. The 800 g for Jetson + D430 + UPS is split
  330 / 100 / 370 g.
- D430: same case as the D435 (user, 2026-11-27): 90 x 25 x 25 mm, 2 x M3 on the back 45 mm apart. Held with 2 x M3 x 6 (about 3 mm of thread in the camera).
- S2 Pro (measured 2026-11-29: disc 71.6, 22.8 tall, 3 ears): the ear holes from `lidar_fit_ring.stl`, the scan window's height above the ears (model 7 mm) and above the disc top (6 mm), the ear bosses' height (bolt length), mass (model 70 g). GPS: the case height (seller 11 mm) and where the plug sits under the PCB (model: front edge, centred).
- Prop plane height above the arm axis (model 47 mm). The lidar plane must stay 20+ mm above it.
- The pod: its real size and where its bracket can bolt to the tray's front (model: 60 x 40 x 30 mm, y 85-125, top on the tray).
- Whether anything else already uses the top plate's (+-15.9, -98.5) and (+-15.9, -71.45) holes (GPS) or
  the bottom plate's lobe holes (side walls), and that nothing between the plates blocks a bolt from below there.
- FC stack: ESC board size (the base fits up to 46 x 46 mm on the 30.5 mm pattern), ESC-FC gap
  (6 mm modelled; at 8 mm the top nuts are 2 mm under the top plate, 10 mm does not fit), and that
  the silver nuts at (+-25.7, +-40.45) take an M3 bolt from the top.
- Which face of the bottom plate has the gold/silver nut flanges (the wall flanges have 0.8 mm
  recesses for them either way).

## Re-running

```bash
cd real/frame/t810_quad && export PYTHONPATH=~/.local/lib/cadpy:.
python3 layout/build_layout.py      # parts, tray DXF/PDF, model -> out/layout/
python3 layout/layout_checks.py     # mass/CG, tip-over, D430 view, lidar ring, flow cone, GPS, overlaps
python3 layout/make_viewer.py       # out/layout/drone_layout_viewer.html
python3 layout/render_layout.py; for v in parts exploded leg rear; do python3 layout/render_layout.py $v; done   # pictures
python3 layout/arm_leg_mode.py      # arm bending mode with the leg on it
python3 layout/pack_walls.py        # the 4 walls -> out/layout/cage_walls_print.zip + print checks
PYTHONPATH=~/.local/lib/cadq:~/.local/lib/cadpy:. python3 layout/fc_mount.py   # FC base -> out/layout/print/fc_mount.*, results/fc_mount_checks.json
python3 layout/fc_mount_render.py   # results/fc_mount_*.png
python3 layout/fc_mount_fea.py      # modes + 10 g landing (PYTHONPATH=~/.local/lib/cadpy:., run memory-capped, ~15 min)
```

Libraries as in [frame-t810-quad.md](frame-t810-quad.md) (manifold3d does the solid modelling).
The FEA command is at the top of `layout/cage_fea.py` (run it in its own memory-capped unit,
~15 min, variants `base` / `spacers`; `TRAY_STIFFENER` and `SW_REAR_GUSSET` in layout.py pick the
tray fix and the gussets).
