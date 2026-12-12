"""Build clear, column-titled side-by-side comparison grids for the geometry-lock benchmark.

Produces two grids:
  1. Annotated grid (MuJoCo contour + 5 semantic keypoints + per-tile SAM metrics & pass/fail border)
  2. Clean grid (pure photos with no overlays, to judge photorealism, lighting seams and sticker-effects)
"""

import argparse

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from vdki import dataset

TILE_W, TILE_H = 440, 330
HEADER_H = 68
SUBBAR_H = 24
GAP = 6

KP_COLORS = [(255, 60, 60), (255, 165, 0), (255, 255, 0), (0, 220, 255), (255, 0, 255)]

COLUMNS = [
    ("d00", "FLUX 3 Sweep", "robot=0.00 (0/16 Steps, Outpaint)"),
    ("d75", "FLUX 3 Sweep", "robot=0.75 (2/16 Steps, tight)"),
    ("d85", "FLUX 3 Sweep", "robot=0.85 (4/16 Steps, tight)"),
    ("d92", "FLUX 3 Sweep", "robot=0.92 (6/16 Steps, tight)"),
    ("a3_065", "FLUX 3 Baseline", "A3: robot=0.65 (1/16 + erode)"),
    ("outpaint_relight", "FLUX 3 Two-Pass", "Outpaint 0.00 + Relight 0.45"),
    ("zimage_depth_inpaint", "ControlNet Lock", "Z-Image Depth + Native Inpaint"),
    ("zimage_depth_diff", "ControlNet Lock", "Z-Image Depth + Diff 0.65 (3/8)"),
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(p, size=size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def draw_overlays(
    im: NDArray[np.uint8], mask: NDArray[np.bool_], kps: NDArray[np.float64], orig_wh: tuple[int, int]
) -> NDArray[np.uint8]:
    h, w = im.shape[:2]
    small_mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(small_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, contours, -1, (0, 255, 0), 1)
    sx, sy = w / orig_wh[0], h / orig_wh[1]
    pts = np.column_stack([kps[:, 0] * sx, kps[:, 1] * sy])
    for i, (u, v) in enumerate(pts):
        cv2.circle(im, (int(round(u)), int(round(v))), 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(im, (int(round(u)), int(round(v))), 3, KP_COLORS[i % len(KP_COLORS)], -1, cv2.LINE_AA)
    return im


def collect_stats(run_name: str, ids: list[str], cols: list[tuple[str, str, str]]) -> dict[str, dict[str, float]]:
    # Pre-collect aggregate metrics per variant
    stats: dict[str, dict[str, float]] = {}
    for var, _, _ in cols:
        recs, precs, ious, shifts, flats, secs = [], [], [], [], [], []
        ok_cnt = 0
        for sid in ids:
            pf = dataset.photo_files(f"{run_name}_{var}", sid)
            if pf["check"].exists():
                c = dataset.read_json(pf["check"])
                ok_cnt += int(c["ok"])
                recs.append(c["recall"])
                precs.append(c["precision"])
                ious.append(c["iou"])
                shifts.append(c["centroid_shift"])
                flats.append(c.get("background_flat", 0.0))
            if pf["meta"].exists():
                m = dataset.read_json(pf["meta"])
                if "seconds" in m:
                    secs.append(m["seconds"])
        stats[var] = {
            "ok": ok_cnt,
            "n": len(recs),
            "recall": float(np.mean(recs)) if recs else 0.0,
            "precision": float(np.mean(precs)) if precs else 0.0,
            "iou": float(np.mean(ious)) if ious else 0.0,
            "shift": float(np.mean(shifts)) if shifts else 0.0,
            "flat": float(np.mean(flats)) if flats else 0.0,
            "sec": float(np.mean(secs)) if secs else 0.0,
        }

    return stats


def build_grid(
    run_name: str, ids: list[str], cols: list[tuple[str, str, str]], out_path: str, annotate: bool
) -> dict[str, dict[str, float]]:
    font_title = load_font(17)
    font_sub = load_font(13)
    font_bar = load_font(13)

    stats = collect_stats(run_name, ids, cols)
    total_cols = 1 + len(cols)
    cell_h = TILE_H + SUBBAR_H
    grid_width = total_cols * TILE_W + (total_cols + 1) * GAP
    grid_height = HEADER_H + len(ids) * (cell_h + GAP) + GAP
    canvas = Image.new("RGB", (grid_width, grid_height), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    # Column headers
    headers = [("Viewport", "MuJoCo Filament", "Reference (5 Keypoints)")] + cols
    for c_idx, (var, h1, h2) in enumerate(headers):
        x0 = GAP + c_idx * (TILE_W + GAP)
        bg = (45, 52, 66) if c_idx == 0 else (38, 44, 54)
        draw.rectangle([x0, GAP, x0 + TILE_W, HEADER_H - 2], fill=bg)
        draw.text((x0 + 8, GAP + 5), h1, fill=(255, 255, 255), font=font_title)
        draw.text((x0 + 8, GAP + 26), h2, fill=(195, 215, 255), font=font_sub)
        if c_idx > 0 and stats[var]["n"] > 0:
            s = stats[var]
            summary = (
                f"{s['ok']}/{s['n']} ok | rec {s['recall']:.2f} prec {s['precision']:.2f} "
                f"IoU {s['iou']:.2f} | {s['sec']:.0f}s"
            )
            col = (
                (120, 240, 140) if s["ok"] == s["n"] else (255, 210, 110) if s["ok"] >= s["n"] - 1 else (255, 130, 130)
            )
            draw.text((x0 + 8, GAP + 44), summary, fill=col, font=font_bar)

    # Rows
    for r_idx, sid in enumerate(ids):
        y0 = HEADER_H + r_idx * (cell_h + GAP)
        vf = dataset.viewport_files(run_name, sid)
        vmeta = dataset.read_json(vf["meta"])
        mask = np.array(Image.open(vf["mask"])) > 0
        kps = np.array(vmeta["keypoints_px"], dtype=float)
        original_width, original_height = vmeta["camera"]["image_size"]
        orig_wh = original_width, original_height

        # Col 0: Filament viewport
        vp_im = np.array(Image.open(vf["rgb"]).convert("RGB").resize((TILE_W, TILE_H), Image.Resampling.LANCZOS))
        if annotate:
            vp_im = draw_overlays(vp_im, mask, kps, orig_wh)
        x0 = GAP
        draw.rectangle([x0, y0, x0 + TILE_W, y0 + SUBBAR_H], fill=(15, 15, 18))
        draw.text(
            (x0 + 6, y0 + 4),
            f"{sid}  {vmeta['robot']} ({vmeta['mount']['type']})",
            fill=(255, 255, 255),
            font=font_bar,
        )
        canvas.paste(Image.fromarray(vp_im), (x0, y0 + SUBBAR_H))

        # Generated variants
        for c_idx, (var, _, _) in enumerate(cols, start=1):
            x0 = GAP + c_idx * (TILE_W + GAP)
            pf = dataset.photo_files(f"{run_name}_{var}", sid)
            if not pf["image"].exists():
                draw.rectangle([x0, y0, x0 + TILE_W, y0 + cell_h], fill=(60, 30, 30))
                draw.text((x0 + 10, y0 + 10), "MISSING", fill=(255, 180, 180), font=font_title)
                continue
            im = np.array(Image.open(pf["image"]).convert("RGB").resize((TILE_W, TILE_H), Image.Resampling.LANCZOS))
            if annotate:
                im = draw_overlays(im, mask, kps, orig_wh)
            tile_img = Image.fromarray(im)

            bar_txt = var
            border_col = None
            if pf["check"].exists():
                c = dataset.read_json(pf["check"])
                status = "OK" if c["ok"] else "REJECT"
                bar_txt = (
                    f"rec {c['recall']:.2f}  prec {c['precision']:.2f}  "
                    f"IoU {c['iou']:.2f}  shift {c['centroid_shift']:.1f}px  {status}"
                )
                border_col = (40, 200, 80) if c["ok"] else (230, 55, 55)

            draw.rectangle([x0, y0, x0 + TILE_W, y0 + SUBBAR_H], fill=(15, 15, 18))
            txt_col = (
                (140, 255, 160) if border_col == (40, 200, 80) else (255, 140, 140) if border_col else (230, 230, 230)
            )
            draw.text((x0 + 6, y0 + 4), bar_txt, fill=txt_col, font=font_bar)
            canvas.paste(tile_img, (x0, y0 + SUBBAR_H))
            if annotate and border_col:
                draw.rectangle([x0, y0 + SUBBAR_H, x0 + TILE_W - 1, y0 + cell_h - 1], outline=border_col, width=3)

    canvas.save(out_path)
    print(f"Saved {out_path} ({grid_width}x{grid_height})")
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot04")
    p.add_argument("--ids", default="000003,000008,000015,000020,000027,000032")
    p.add_argument("--out-prefix", default="data/previews/compare_geometry_lock")
    args = p.parse_args()
    ids = args.ids.split(",")

    stats = build_grid(args.run, ids, COLUMNS, f"{args.out_prefix}_annotated.png", annotate=True)
    build_grid(args.run, ids, COLUMNS, f"{args.out_prefix}_clean.png", annotate=False)

    print("\n=== SUMMARY TABLE ===")
    print(f"{'Variant':22s} {'OK':>5s} {'Rec':>6s} {'Prec':>6s} {'IoU':>6s} {'Shift':>7s} {'Flat':>6s} {'Sec':>6s}")
    for var, _, _ in COLUMNS:
        s = stats[var]
        print(
            f"{var:22s} {s['ok']:2d}/{s['n']:<2d} {s['recall']:6.3f} {s['precision']:6.3f} "
            f"{s['iou']:6.3f} {s['shift']:6.1f}px {s['flat']:6.2f} {s['sec']:5.1f}s"
        )


if __name__ == "__main__":
    main()
