"""Teil 3 - Live-Demo: Posen (CNN) und Bewegungen (eigenes Verfahren) in Video oder Kamera erkennen und farbig markieren.

    python scripts/run_demo.py --pose-run experiments/runs/20270115-101500_cnn_best \
        --motion-model experiments/runs_motion/20270110-120000_knn/motion_model.pkl \
        --video data/videos/demo.mp4 --roi 320,80,640,720 --tracker color --hsv-lower 40,80,80 --hsv-upper 85,255,255

    python scripts/run_demo.py --pose-run ... --camera 0 --tracker csrt         # Webcam, Greifer-Box per Hand wählen
    python scripts/run_demo.py --pose-run ... --video clip.mp4 --out report/figures/demo_annotiert.mp4 --no-show

Ohne --motion-model wird nur die Pose erkannt, ohne --pose-run nur die Bewegung.
"""
import _bootstrap  # noqa: F401
import argparse

from robotpose.integration.pipeline import IntegratedRecognizer, PoseRecognizer, run_on_video
from robotpose.motion.classifiers import MotionModelBundle
from robotpose.motion.tracking import ColorMarkerTracker, MotionCentroidTracker, OpenCVBoxTracker


def parse_ints(s: str) -> tuple[int, ...]:
    return tuple(int(v) for v in s.split(","))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose-run", help="Run-Ordner mit model.keras (Teil 1)")
    ap.add_argument("--motion-model", help="motion_model.pkl (Teil 2)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--camera", type=int)
    ap.add_argument("--roi", type=parse_ints, help="feste Roboter-ROI x,y,w,h (sonst ganzes Bild)")
    ap.add_argument("--tracker", default="color", choices=["color", "csrt", "kcf", "mil", "motion", "none"])
    ap.add_argument("--hsv-lower", type=parse_ints, default=(40, 80, 80))
    ap.add_argument("--hsv-upper", type=parse_ints, default=(85, 255, 255))
    ap.add_argument("--window", type=float, default=2.0, help="Bewegungsfenster in Sekunden")
    ap.add_argument("--pose-every", type=int, default=3)
    ap.add_argument("--out", help="annotiertes Video speichern (mp4)")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    pose = PoseRecognizer.from_run_dir(args.pose_run) if args.pose_run else None
    motion = MotionModelBundle.load(args.motion_model) if args.motion_model else None
    if args.tracker == "none":
        tracker = None
    elif args.tracker == "color":
        tracker = ColorMarkerTracker(args.hsv_lower, args.hsv_upper)
    elif args.tracker == "motion":
        tracker = MotionCentroidTracker()
    else:
        tracker = OpenCVBoxTracker(kind=args.tracker.upper())

    rec = IntegratedRecognizer(pose=pose, motion=motion, tracker=tracker, roi_box=args.roi,
                               window_seconds=args.window, pose_every=args.pose_every)
    source = args.video if args.video is not None else args.camera
    n = run_on_video(rec, source, out_path=args.out, show=not args.no_show)
    print(f"{n} Frames verarbeitet." + (f" Ausgabe: {args.out}" if args.out else ""))


if __name__ == "__main__":
    main()
