#!/usr/bin/env python3
"""Generate the floor and wall textures for the indoor_room and realism models.

Optical flow and stereo matching both need visual texture; a plain grey or smooth shiny white floor
gives flow quality ~0 and starves KLT/FAST feature trackers. Re-run with a different --floor style
to test hard surfaces:

    python3 sim/tools/make_textures.py                       # textured concrete (default)
    python3 sim/tools/make_textures.py --floor dark          # near-black, very low contrast
    python3 sim/tools/make_textures.py --floor plain         # uniform grey, no features at all
    python3 sim/tools/make_textures.py --floor shiny_white   # glossy/featureless white floor (log25/log26)
    python3 sim/tools/make_textures.py --wall painted        # near-featureless walls (what the D430 sees)
    python3 sim/tools/make_textures.py --shiny-only          # only write shiny_white.png (keep floor/wall.png)
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "models" / "indoor_room" / "materials" / "textures"


def noise(rng, shape, cell):
    """Smooth random pattern with features about `cell` pixels wide."""
    h, w = shape
    small = rng.random((h // cell + 2, w // cell + 2))
    img = Image.fromarray((small * 255).astype(np.uint8)).resize((w + 2 * cell, h + 2 * cell), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32)[cell : cell + h, cell : cell + w] / 255.0


def shiny_white(rng, size=512):
    """Smooth/glossy featureless white floor (log25/log26 epoxy/marble tile patch).

    Uniform bright white (246 / 255, zero uint8 quantization contours) so Gazebo's PBR glossy
    material (roughness=0.06, specular=0.85) supplies only smooth specular sheen while KLT /
    Shi-Tomasi (goodFeaturesToTrack), FAST (OpenVINS), and OpticalFlowOpenCV find zero corners.
    """
    _ = rng
    return np.full((size, size), 246, dtype=np.uint8)


def floor(style, rng, size=2048):
    if style == "plain":
        return np.full((size, size), 128, np.uint8)
    if style == "shiny_white":
        return shiny_white(rng, size=size)
    # The floor is 20 m wide, so 1 px is about 1 cm. Mix feature sizes from 4 cm to 60 cm so the
    # flow camera sees detail from 0.3 m up to several metres of altitude.
    img = 0.45 * noise(rng, (size, size), 64) + 0.35 * noise(rng, (size, size), 16) + 0.20 * noise(rng, (size, size), 4)
    img = (img - img.min()) / (img.max() - img.min())
    if style == "dark":
        return (10 + 14 * img).astype(np.uint8)
    out = 60 + 150 * img
    out[::50, :] *= 0.6  # tile joints every 0.5 m
    out[:, ::50] *= 0.6
    return out.clip(0, 255).astype(np.uint8)


def wall(style, rng, w=2048, h=512):
    # Walls, pillars and boxes all use this texture; it is what the forward D430 sees.
    img = 0.5 * noise(rng, (h, w), 32) + 0.3 * noise(rng, (h, w), 8) + 0.2 * rng.random((h, w)).astype(np.float32)
    if style == "painted":  # smooth painted plaster: a few grey levels of blotchiness, no edges
        return (165 + 8 * noise(rng, (h, w), 128)).astype(np.uint8)
    if style == "dark":  # dim, low-contrast brick (unlit corner, dark paint)
        return (12 + 16 * (img - img.min()) / (img.max() - img.min())).astype(np.uint8)
    out = 90 + 130 * (img - img.min()) / (img.max() - img.min())
    for row in range(0, h, 32):  # brick courses
        out[row : row + 2, :] *= 0.55
        offset = 32 if (row // 32) % 2 else 0
        for col in range(offset, w, 64):
            out[row : row + 32, col : col + 2] *= 0.55
    return out.clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", choices=["concrete", "dark", "plain", "shiny_white"], default="concrete")
    ap.add_argument("--wall", choices=["brick", "painted", "dark"], default="brick")
    ap.add_argument("--out", type=Path, default=OUT, help="output texture directory")
    ap.add_argument("--shiny-only", action="store_true", help="only write shiny_white.png without overwriting floor/wall")
    args = ap.parse_args()
    rng = np.random.default_rng(7)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.shiny_only:
        Image.fromarray(floor(args.floor, rng)).convert("RGB").save(args.out / "floor.png")
        Image.fromarray(wall(args.wall, rng)).convert("RGB").save(args.out / "wall.png")
    rng_sw = np.random.default_rng(19)
    Image.fromarray(shiny_white(rng_sw, size=512)).convert("RGB").save(args.out / "shiny_white.png")
    if args.shiny_only:
        print(f"wrote {args.out}/shiny_white.png")
    else:
        print(f"wrote {args.out}/floor.png ({args.floor}), wall.png ({args.wall}), shiny_white.png")


if __name__ == "__main__":
    main()
