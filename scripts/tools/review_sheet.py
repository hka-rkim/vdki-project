"""Review sheet of a run: per sample the viewport and the FLUX photo with the MuJoCo robot outline (green) and
keypoints drawn on top, to check by eye that FLUX kept pose and framing (outline and keypoints must still sit
on the robot in the photo). With a check_photos.py result the frame is green (ok) or red (rejected).

    uv run --extra data-generation scripts/tools/review_sheet.py --run pilot01 --out data/previews/pilot01_review.png
"""

import argparse

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from vdki import dataset

TILE_H = 360


def overlay(im: Image.Image, kps: list[list[float]], scale: float, mask: NDArray[np.bool_]) -> Image.Image:
    small = cv2.resize(mask.astype(np.uint8), im.size, interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    arr = np.array(im)
    cv2.drawContours(arr, contours, -1, (0, 255, 0), 2)
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    pts = [(u * scale, v * scale) for u, v in kps]
    d.line(pts, fill=(0, 220, 255), width=3)
    for x, y in pts:
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 0, 200), outline="black")
    return im


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="viewport run")
    p.add_argument("--photos", help="photo folder name under data/photos (default: same as --run)")
    p.add_argument("--out", required=True)
    p.add_argument("--cols", type=int, default=2, help="samples per row (each sample = viewport + photo)")
    args = p.parse_args()
    args.photos = args.photos or args.run

    font = ImageFont.load_default(size=15)
    tiles = []
    for sid in dataset.list_ids(dataset.viewport_dir(args.run)):
        vf, pf = dataset.viewport_files(args.run, sid), dataset.photo_files(args.photos, sid)
        if not pf["image"].exists():
            continue
        meta, pmeta = dataset.read_json(vf["meta"]), dataset.read_json(pf["meta"])
        vp = Image.open(vf["rgb"]).convert("RGB")
        ph = Image.open(pf["image"]).convert("RGB")
        vp = vp.resize((round(vp.width * TILE_H / vp.height), TILE_H))
        ph = ph.resize(vp.size)  # FLUX keeps the aspect ratio, so keypoints scale with the viewport
        scale = TILE_H / Image.open(vf["rgb"]).height
        pair = Image.new("RGB", (vp.width * 2 + 4, TILE_H + 40), "white")
        pair.paste(vp, (0, 40))
        mask = np.array(Image.open(vf["mask"])) > 0
        pair.paste(overlay(ph, meta["keypoints_px"], scale, mask), (vp.width + 4, 40))
        v = pmeta["variables"]
        d = ImageDraw.Draw(pair)
        check = pf["check"]
        status = ""
        if check.exists():
            c = dataset.read_json(check)
            status = f"rec {c['recall']:.2f} prec {c['precision']:.2f} {'ok' if c['ok'] else 'REJECT'}  "
            d.rectangle(
                [0, 0, pair.width - 1, pair.height - 1],
                outline=(0, 160, 0) if c["ok"] else (220, 0, 0),
                width=4,
            )
        d.text(
            (4, 2),
            f"{status}{sid}  {meta['robot']}  {meta.get('mount', {}).get('type', '')}  |  {v['setting'][:60]}",
            fill="black",
            font=font,
        )
        d.text(
            (4, 20),
            f"{v['lighting']}  |  {v.get('camera', '')}  |  {pmeta['seconds']:.0f} s",
            fill="black",
            font=font,
        )
        tiles.append(pair)
    if not tiles:
        raise SystemExit(f"no photos in run {args.run}")
    w, h = tiles[0].size
    rows = -(-len(tiles) // args.cols)
    sheet = Image.new("RGB", (args.cols * (w + 12), rows * (h + 12)), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % args.cols) * (w + 12), (i // args.cols) * (h + 12)))
    sheet.save(args.out)
    print(args.out, len(tiles), "samples")


if __name__ == "__main__":
    main()
