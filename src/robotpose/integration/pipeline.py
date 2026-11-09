"""Teil 3 - Gesamtsystem: statische Pose (CNN) + Bewegung (eigene Verfahren) in EINEM Programm.

Ablauf pro Videobild (siehe auch docs/04_Vorgehen_Teil3_Integration.md, Ablaufgraph):

    Frame
      ├─> Roboter-ROI (fest eingestellt oder per Tracker/Detektor)            [fremdes Verfahren erlaubt]
      │     └─> preprocess_image (exakt wie im Training) ─> Pose-CNN ─> Pose + Wahrscheinlichkeit
      │                                                       (nur alle `pose_every` Frames, geglättet)
      └─> TCP-Tracker ─> Punkt ─> gleitendes Zeitfenster (deque)              [fremdes Verfahren erlaubt]
            └─> trajectory_features ─> eigener Klassifikator ─> Bewegung       (nur wenn genug Bewegung)

    Anzeige: Rahmen um die ROI in der Farbe der Pose, Bahn + Rahmen um die Bahn in der Farbe der Bewegung,
             Textzeile mit beiden Ergebnissen und Wahrscheinlichkeiten.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from robotpose.config import MOTION_COLORS_BGR, POSE_COLORS_BGR, POSE_LABELS_DE, MOTION_LABELS_DE
from robotpose.data.preprocess import PreprocessConfig, preprocess_image
from robotpose.motion.classifiers import MotionModelBundle
from robotpose.motion.features import trajectory_to_vector
from robotpose.motion.tracking import Tracker, draw_trajectory

Box = tuple[int, int, int, int]


@dataclass
class PoseResult:
    label: str
    proba: np.ndarray
    box: Box


@dataclass
class MotionResult:
    label: str
    proba: np.ndarray
    points: np.ndarray
    box: Box | None


class PoseRecognizer:
    """Hüllt das Keras-Modell + passende Vorverarbeitung ein und glättet die Vorhersage über mehrere Frames."""

    def __init__(self, model, classes: list[str], preprocess: PreprocessConfig | None, smooth_n: int = 5) -> None:
        self.model = model
        self.classes = classes
        self.preprocess = preprocess or PreprocessConfig()
        self.history: deque[np.ndarray] = deque(maxlen=smooth_n)

    @classmethod
    def from_run_dir(cls, run_dir: str | Path, smooth_n: int = 5) -> "PoseRecognizer":
        from robotpose.training.train import load_run_model
        model, labels, pp = load_run_model(run_dir)
        cfg = PreprocessConfig.from_dict(pp)
        if labels.get("grayscale"):
            cfg.grayscale = True
        shape = labels.get("input_shape")
        if shape:
            cfg.image_size = (int(shape[0]), int(shape[1]))
        return cls(model, labels["classes"], cfg, smooth_n)

    def predict(self, roi_bgr: np.ndarray) -> tuple[str, np.ndarray]:
        x = preprocess_image(roi_bgr, self.preprocess)
        proba = self.model.predict(x[np.newaxis], verbose=0)[0]
        self.history.append(proba)
        mean = np.mean(self.history, axis=0)
        return self.classes[int(mean.argmax())], mean


@dataclass
class IntegratedRecognizer:
    pose: PoseRecognizer | None
    motion: MotionModelBundle | None
    tracker: Tracker | None
    roi_box: Box | None = None            # feste ROI (x, y, w, h); None = ganzes Bild
    fps: float = 30.0
    window_seconds: float = 2.0           # Länge des Bewegungsfensters
    pose_every: int = 3                   # CNN nur jeden n-ten Frame (Rechenzeit)
    min_path_px: float = 15.0             # darunter gilt: keine Bewegung
    _frame_idx: int = field(default=0, init=False)
    _points: deque = field(default_factory=deque, init=False)
    _last_pose: PoseResult | None = field(default=None, init=False)
    _last_motion: MotionResult | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._points = deque(maxlen=max(5, int(self.window_seconds * self.fps)))

    # -- Erkennung --------------------------------------------------------------
    def _roi(self, frame: np.ndarray) -> Box:
        if self.roi_box is not None:
            return self.roi_box
        h, w = frame.shape[:2]
        return (0, 0, w, h)

    def process(self, frame: np.ndarray) -> tuple[PoseResult | None, MotionResult | None]:
        self._frame_idx += 1
        if self.pose is not None and self._frame_idx % self.pose_every == 0:
            x, y, w, h = self._roi(frame)
            roi = frame[y : y + h, x : x + w]
            if roi.size:
                label, proba = self.pose.predict(roi)
                self._last_pose = PoseResult(label, proba, (x, y, w, h))

        if self.tracker is not None:
            if self._frame_idx == 1:
                self.tracker.init(frame)
            p = self.tracker.update(frame)
            if p is not None:
                self._points.append(p)
            if self.motion is not None and len(self._points) >= 10:
                pts = np.asarray(self._points, dtype=float)
                path_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
                if path_len < self.min_path_px:
                    label, proba = "sonstiges", np.zeros(len(self.motion.classes))
                else:
                    label, proba = self.motion.predict(trajectory_to_vector(pts, self.fps))
                x0, y0 = pts.min(axis=0).astype(int)
                x1, y1 = pts.max(axis=0).astype(int)
                self._last_motion = MotionResult(label, proba, pts, (x0 - 10, y0 - 10, x1 - x0 + 20, y1 - y0 + 20))
        return self._last_pose, self._last_motion

    # -- Visualisierung -------------------------------------------------------------
    def annotate(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        y_text = 28
        if self._last_pose is not None:
            r = self._last_pose
            color = POSE_COLORS_BGR.get(r.label, (255, 255, 255))
            x, y, w, h = r.box
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 3)
            txt = f"Pose: {POSE_LABELS_DE.get(r.label, r.label)} ({r.proba.max():.0%})"
            cv2.putText(out, txt, (10, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
            y_text += 30
        if self._last_motion is not None:
            r = self._last_motion
            color = MOTION_COLORS_BGR.get(r.label, (255, 255, 255))
            draw_trajectory(out, r.points, color)
            if r.box is not None:
                x, y, w, h = r.box
                cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            conf = f" ({r.proba.max():.0%})" if r.proba.sum() > 0 else ""
            txt = f"Bewegung: {MOTION_LABELS_DE.get(r.label, r.label)}{conf}"
            cv2.putText(out, txt, (10, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        return out

    def reset(self) -> None:
        self._frame_idx = 0
        self._points.clear()
        self._last_pose = None
        self._last_motion = None
        if self.pose is not None:
            self.pose.history.clear()


def run_on_video(recognizer: IntegratedRecognizer, source: str | int, out_path: str | Path | None = None,
                 show: bool = True, max_frames: int | None = None) -> int:
    """Verarbeitet Videodatei oder Kamera (source=0). Optional Ergebnisvideo schreiben. Rückgabe: Anzahl Frames."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Quelle kann nicht geöffnet werden: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or recognizer.fps
    recognizer.fps = float(fps) if fps > 0 else recognizer.fps
    writer = None
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and n >= max_frames):
                break
            recognizer.process(frame)
            vis = recognizer.annotate(frame)
            if out_path is not None:
                if writer is None:
                    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), recognizer.fps,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if show:
                cv2.imshow("RKIM Gesamtsystem (q = Ende)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            n += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return n
