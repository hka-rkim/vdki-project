"""HSV-Bereich für den Farbmarker-Tracker finden (Schieberegler, live).

    python scripts/hsv_tuner.py --video data/videos/linear/clip01.mp4
    python scripts/hsv_tuner.py --camera 0
    python scripts/hsv_tuner.py --image data/raw/beispiel.jpg

Regler so einstellen, dass NUR der Marker weiß ist. Die Werte unten im Fenster dann an
scripts/extract_trajectories.py / run_demo.py übergeben (--hsv-lower h,s,v --hsv-upper h,s,v).
Tipp: Grün ~ H 40-85, Rot ~ H 0-10 oder 170-180, Blau ~ H 95-130. S und V mind. ~80, damit Weiß/Grau wegfallen.
"""
import _bootstrap  # noqa: F401
import argparse

import cv2
import numpy as np


def nothing(_):
    pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--camera", type=int)
    src.add_argument("--image")
    args = ap.parse_args()

    win = "HSV-Tuner (q = Ende)"
    cv2.namedWindow(win)
    for name, val, mx in (("H min", 40, 179), ("H max", 85, 179), ("S min", 80, 255), ("S max", 255, 255),
                          ("V min", 80, 255), ("V max", 255, 255)):
        cv2.createTrackbar(name, win, val, mx, nothing)

    cap = None
    still = None
    if args.image:
        still = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        cap = cv2.VideoCapture(args.video if args.video else args.camera)

    while True:
        if still is not None:
            frame = still.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Video in Schleife
                continue
        vals = [cv2.getTrackbarPos(n, win) for n in ("H min", "H max", "S min", "S max", "V min", "V max")]
        lower = np.array([vals[0], vals[2], vals[4]])
        upper = np.array([vals[1], vals[3], vals[5]])
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        vis = np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        scale = min(1.0, 1400 / vis.shape[1])
        vis = cv2.resize(vis, None, fx=scale, fy=scale)
        cv2.putText(vis, f"--hsv-lower {lower[0]},{lower[1]},{lower[2]} --hsv-upper {upper[0]},{upper[1]},{upper[2]}",
                    (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(win, vis)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    print(f"--hsv-lower {lower[0]},{lower[1]},{lower[2]} --hsv-upper {upper[0]},{upper[1]},{upper[2]}")


if __name__ == "__main__":
    main()
