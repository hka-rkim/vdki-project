"""Side-by-side comparison of photo variants of one viewport run (different generation settings / backends).

    uv run --extra data-generation scripts/tools/compare_variants.py --run pilot02 --photos pilot02_A pilot02_B \
        --out data/previews/compare.png [--ids 000001,000019]

Per sample one row: viewport, then each variant with the MuJoCo robot outline (green) and its check result
(frame green = ok, red = rejected; from scripts/check_photos.py). Also prints the ok rate per variant.
"""

import argparse

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from vdki import dataset

TILE_W, TILE_H = 480, 360


def tile(
    img: Image.Image,
    mask: NDArray[np.bool_] | None,
    title: str,
    frame: tuple[int, int, int] | None,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> Image.Image:
    im = np.array(img.convert("RGB").resize((TILE_W, TILE_H)))
    if mask is not None:
        small = cv2.resize(mask.astype(np.uint8), (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, contours, -1, (0, 255, 0), 1)
    out = Image.fromarray(im)
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, TILE_W, 22], fill="black")
    d.text((5, 3), title, fill="white", font=font)
    if frame:
        d.rectangle([0, 0, TILE_W - 1, TILE_H - 1], outline=frame, width=5)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="viewport run")
    p.add_argument("--photos", nargs="+", required=True, help="photo folders to compare")
    p.add_argument("--out", required=True)
    p.add_argument("--ids", help="comma-separated sample ids (default: all)")
    p.add_argument("--outline", action="store_true", help="draw the MuJoCo robot outline on the photos")
    args = p.parse_args()

    font = ImageFont.load_default(size=16)
    ids = args.ids.split(",") if args.ids else dataset.list_ids(dataset.viewport_dir(args.run))
    stats = {v: [0, 0] for v in args.photos}
    rows = []
    for sid in ids:
        vf = dataset.viewport_files(args.run, sid)
        meta = dataset.read_json(vf["meta"])
        mask = np.array(Image.open(vf["mask"])) > 0
        row = [tile(Image.open(vf["rgb"]), None, f"{sid} {meta['robot']} ({meta['mount']['type']})", None, font)]
        for v in args.photos:
            pf = dataset.photo_files(v, sid)
            if not pf["image"].exists():
                row.append(Image.new("RGB", (TILE_W, TILE_H), "white"))
                continue
            title, frame = v, None
            if pf["check"].exists():
                c = dataset.read_json(pf["check"])
                stats[v][0] += c["ok"]
                stats[v][1] += 1
                frame = (0, 170, 0) if c["ok"] else (220, 0, 0)
                title += f"  rec {c['recall']:.2f} prec {c['precision']:.2f} flat {c.get('background_flat', 0):.2f}"
            row.append(tile(Image.open(pf["image"]), mask if args.outline else None, title, frame, font))
        rows.append(row)
    cols = 1 + len(args.photos)
    sheet = Image.new("RGB", (cols * (TILE_W + 4), len(rows) * (TILE_H + 4)), "white")
    for r, row in enumerate(rows):
        for col, t in enumerate(row):
            sheet.paste(t, (col * (TILE_W + 4), r * (TILE_H + 4)))
    sheet.save(args.out)
    for v, (ok, n) in stats.items():
        print(f"{v}: {ok}/{n} ok")
    print(args.out)


if __name__ == "__main__":
    main()
