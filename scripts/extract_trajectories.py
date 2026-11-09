"""Schritt 2.2 - Bahnen aus Videoschnipseln extrahieren (Tracking) und als CSV ablegen.

Ablage der Videos:  data/videos/<klasse>/<clip>.mp4      (klasse = ptp | linear | zirkular | sonstiges)
Ausgabe:            data/trajectories/<klasse>/<clip>.csv

    python scripts/extract_trajectories.py --tracker color --hsv-lower 40,80,80 --hsv-upper 85,255,255
    python scripts/extract_trajectories.py --tracker csrt --show          # Box pro Video von Hand wählen
    python scripts/extract_trajectories.py --tracker motion               # Hintergrundsubtraktion
    python scripts/extract_trajectories.py --video data/videos/linear/clip01.mp4 --label linear --tracker color ...

Den HSV-Bereich für --tracker color vorher mit scripts/hsv_tuner.py bestimmen.
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

from robotpose.config import MOTION_CLASSES, TRAJECTORY_DIR, VIDEO_DIR, VIDEO_EXTENSIONS
from robotpose.motion.tracking import (ColorMarkerTracker, MotionCentroidTracker, OpenCVBoxTracker,
                                       extract_trajectory, save_trajectory_csv)


def parse_triple(s: str) -> tuple[int, int, int]:
    parts = [int(v) for v in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Format: h,s,v  z. B. 40,80,80")
    return parts[0], parts[1], parts[2]


def make_tracker(args):
    if args.tracker == "color":
        return ColorMarkerTracker(args.hsv_lower, args.hsv_upper)
    if args.tracker == "motion":
        return MotionCentroidTracker()
    return OpenCVBoxTracker(kind=args.tracker.upper())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="einzelnes Video (sonst alle unter data/videos/<klasse>/)")
    ap.add_argument("--label", choices=MOTION_CLASSES, help="Klasse für --video")
    ap.add_argument("--tracker", default="color", choices=["color", "csrt", "kcf", "mil", "motion"])
    ap.add_argument("--hsv-lower", type=parse_triple, default=(40, 80, 80))
    ap.add_argument("--hsv-upper", type=parse_triple, default=(85, 255, 255))
    ap.add_argument("--show", action="store_true", help="Tracking live anzeigen")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    jobs: list[tuple[Path, str]] = []
    if args.video:
        if not args.label:
            raise SystemExit("--label fehlt")
        jobs.append((Path(args.video), args.label))
    else:
        for cls in MOTION_CLASSES:
            for p in sorted((VIDEO_DIR / cls).glob("*")):
                if p.suffix.lower() in VIDEO_EXTENSIONS:
                    jobs.append((p, cls))
    if not jobs:
        raise SystemExit(f"Keine Videos gefunden unter {VIDEO_DIR}/<klasse>/")

    for video, label in jobs:
        out = TRAJECTORY_DIR / label / (video.stem + ".csv")
        if out.exists() and not args.overwrite:
            print("übersprungen (existiert):", out.name)
            continue
        pts, fps = extract_trajectory(video, make_tracker(args), show=args.show)
        save_trajectory_csv(pts, fps, out, label=label, source=video.as_posix())
        print(f"{video.name}: {len(pts)} Frames @ {fps:.1f} fps -> {out}")


if __name__ == "__main__":
    main()
