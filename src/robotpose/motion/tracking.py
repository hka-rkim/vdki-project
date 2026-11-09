"""Tracking: aus einem Videoschnipsel die Bahn des Werkzeugpunkts (TCP) gewinnen (Teil 2, Vorverarbeitung).

Laut Aufgabe dürfen für das TRACKING fremde Verfahren verwendet werden (nur die Klassifikation muss
selbst gebaut sein). Hier drei Varianten, von einfach bis robust:

    ColorMarkerTracker     Ein farbiger Marker (z. B. grünes Klebeband) am Flansch/Greifer; HSV-Schwellwert,
                           größte Fläche -> Schwerpunkt. Sehr robust, wenn die Farbe sonst nicht vorkommt.
                           EMPFEHLUNG für die Datenaufnahme im Labor!
    OpenCVBoxTracker       CSRT/KCF/MIL-Tracker aus OpenCV: einmal Rechteck um den Greifer ziehen, dann verfolgen.
    MotionCentroidTracker  Hintergrundsubtraktion (MOG2): Schwerpunkt aller bewegten Pixel. Kein Marker nötig,
                           aber der Schwerpunkt des ganzen Arms ist nicht der TCP -> ungenauere Bahnform.

Alle liefern pro Frame einen Punkt (x, y) oder None (verloren). `extract_trajectory` führt das für ein
Video aus und füllt Lücken per Interpolation.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator, Protocol

import cv2
import numpy as np

Point = tuple[float, float]


class Tracker(Protocol):
    def init(self, frame: np.ndarray) -> None: ...
    def update(self, frame: np.ndarray) -> Point | None: ...


# --------------------------------------------------------------------------------------
class ColorMarkerTracker:
    """HSV-Farbschwellwert. Beispiel grünes Tape: lower=(40, 80, 80), upper=(85, 255, 255).

    Tipp: Den passenden Bereich mit scripts/hsv_tuner.py ermitteln (Schieberegler).
    """

    def __init__(self, hsv_lower: tuple[int, int, int], hsv_upper: tuple[int, int, int], min_area: int = 30,
                 open_kernel: int = 5) -> None:
        self.lower = np.array(hsv_lower, dtype=np.uint8)
        self.upper = np.array(hsv_upper, dtype=np.uint8)
        self.min_area = min_area
        self.kernel = np.ones((open_kernel, open_kernel), np.uint8)
        self.last_mask: np.ndarray | None = None

    def init(self, frame: np.ndarray) -> None:
        return None

    def mask(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, self.lower, self.upper)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel)
        self.last_mask = m
        return m

    def update(self, frame: np.ndarray) -> Point | None:
        m = self.mask(frame)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < self.min_area:
            return None
        mom = cv2.moments(c)
        if mom["m00"] == 0:
            return None
        return mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]


# --------------------------------------------------------------------------------------
def _create_cv_tracker(kind: str):
    kind = kind.upper()
    candidates = {
        "CSRT": ["TrackerCSRT_create", "legacy.TrackerCSRT_create"],
        "KCF": ["TrackerKCF_create", "legacy.TrackerKCF_create"],
        "MIL": ["TrackerMIL_create", "legacy.TrackerMIL_create"],
    }
    for name in candidates.get(kind, []):
        obj = cv2
        try:
            for part in name.split("."):
                obj = getattr(obj, part)
            return obj()
        except AttributeError:
            continue
    raise RuntimeError(f"Tracker {kind} nicht verfügbar - 'opencv-contrib-python' installieren (nicht opencv-python).")


class OpenCVBoxTracker:
    """Verfolgt ein Rechteck (z. B. um den Greifer). Punkt = Rechteckmitte."""

    def __init__(self, init_box: tuple[int, int, int, int] | None = None, kind: str = "CSRT") -> None:
        self.init_box = init_box
        self.kind = kind
        self._tracker = None
        self.last_box: tuple[int, int, int, int] | None = None

    def init(self, frame: np.ndarray) -> None:
        box = self.init_box
        if box is None:  # interaktiv auswählen
            box = cv2.selectROI("Greifer markieren (ENTER)", frame, showCrosshair=True, fromCenter=False)
            cv2.destroyWindow("Greifer markieren (ENTER)")
            if box == (0, 0, 0, 0):
                raise RuntimeError("Keine Box gewählt.")
        self._tracker = _create_cv_tracker(self.kind)
        self._tracker.init(frame, tuple(int(v) for v in box))
        self.last_box = tuple(int(v) for v in box)  # type: ignore[assignment]

    def update(self, frame: np.ndarray) -> Point | None:
        if self._tracker is None:
            self.init(frame)
            return self.update(frame) if self.last_box is None else (self.last_box[0] + self.last_box[2] / 2,
                                                                   self.last_box[1] + self.last_box[3] / 2)
        ok, box = self._tracker.update(frame)
        if not ok:
            return None
        x, y, w, h = box
        self.last_box = (int(x), int(y), int(w), int(h))
        return x + w / 2, y + h / 2


# --------------------------------------------------------------------------------------
class MotionCentroidTracker:
    """Schwerpunkt der bewegten Pixel (MOG2-Hintergrundmodell). Kamera muss still stehen."""

    def __init__(self, history: int = 200, var_threshold: float = 32.0, min_area: int = 200) -> None:
        self._bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=False)
        self.min_area = min_area
        self.last_mask: np.ndarray | None = None

    def init(self, frame: np.ndarray) -> None:
        self._bg.apply(frame)

    def update(self, frame: np.ndarray) -> Point | None:
        m = self._bg.apply(frame)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        self.last_mask = m
        if cv2.countNonZero(m) < self.min_area:
            return None
        mom = cv2.moments(m, binaryImage=True)
        return mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]


# --------------------------------------------------------------------------------------
def iter_video_frames(path: str | Path, max_frames: int | None = None) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video kann nicht geöffnet werden: {path}")
    try:
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames is not None and n >= max_frames):
                break
            yield frame
            n += 1
    finally:
        cap.release()


def video_fps(path: str | Path, default: float = 30.0) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or default
    cap.release()
    return float(fps) if fps > 0 else default


def interpolate_missing(points: np.ndarray) -> np.ndarray:
    """Füllt NaN-Lücken linear (Tracker-Aussetzer). Rand-NaNs werden mit dem nächsten gültigen Wert gefüllt."""
    pts = np.asarray(points, dtype=float).copy()
    if len(pts) == 0:
        return pts
    for j in range(pts.shape[1]):
        col = pts[:, j]
        ok = ~np.isnan(col)
        if ok.sum() == 0:
            pts[:, j] = 0.0
        elif ok.sum() < len(col):
            pts[:, j] = np.interp(np.arange(len(col)), np.where(ok)[0], col[ok])
    return pts


def extract_trajectory(video_path: str | Path, tracker: Tracker, max_frames: int | None = None,
                       show: bool = False) -> tuple[np.ndarray, float]:
    """Verfolgt den TCP durch das Video. Rückgabe: (Punkte (N,2) mit Lücken gefüllt, fps)."""
    fps = video_fps(video_path)
    raw: list[Point | None] = []
    first = True
    for frame in iter_video_frames(video_path, max_frames):
        if first:
            tracker.init(frame)
            first = False
        p = tracker.update(frame)
        raw.append(p)
        if show:
            vis = frame.copy()
            if p is not None:
                cv2.circle(vis, (int(p[0]), int(p[1])), 6, (0, 0, 255), -1)
            cv2.imshow("Tracking (q = Abbruch)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if show:
        cv2.destroyAllWindows()
    arr = np.array([[np.nan, np.nan] if p is None else p for p in raw], dtype=float).reshape(-1, 2)
    return interpolate_missing(arr), fps


def save_trajectory_csv(points: np.ndarray, fps: float, path: str | Path, label: str | None = None,
                        source: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["# fps", fps, "label", label or "", "source", source or ""])
        w.writerow(["frame", "x", "y"])
        for i, (x, y) in enumerate(points):
            w.writerow([i, f"{x:.3f}", f"{y:.3f}"])


def load_trajectory_csv(path: str | Path) -> tuple[np.ndarray, float, str]:
    """Rückgabe: (Punkte, fps, label)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    fps, label = 30.0, ""
    if rows and rows[0] and rows[0][0].startswith("#"):
        fps = float(rows[0][1])
        label = rows[0][3] if len(rows[0]) > 3 else ""
        rows = rows[1:]
    rows = rows[1:]  # Kopfzeile frame,x,y
    pts = np.array([[float(r[1]), float(r[2])] for r in rows if len(r) >= 3], dtype=float)
    return pts, fps, label


def draw_trajectory(frame: np.ndarray, points: np.ndarray, color: tuple[int, int, int], thickness: int = 2) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    pts = pts[~np.isnan(pts).any(axis=1)]
    if len(pts) >= 2:
        cv2.polylines(frame, [pts.astype(np.int32).reshape(-1, 1, 2)], False, color, thickness)
    if len(pts):
        cv2.circle(frame, tuple(int(v) for v in pts[-1]), 5, color, -1)
    return frame
