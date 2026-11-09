"""ROI = Region of Interest: den Roboter(arm) aus dem Gesamtbild ausschneiden (Aufgabe 1.3).

Zwei Wege:
    1. Manuell mit diesem Werkzeug (Rechteck ziehen, Zifferntaste = Klasse). Für einige hundert
       Bilder völlig ausreichend und zuverlässig - und man lernt die Daten dabei richtig kennen.
    2. Automatisch: Ein beliebiger Detektor darf laut Aufgabe für das FINDEN der ROI verwendet
       werden (z. B. YOLO, Hintergrundsubtraktion, Farbsegmentierung) - nur NICHT zur Klassifikation.
       Dafür gibt es den Haken `propose_boxes` (Funktion: Bild -> Liste von Boxen).

Tastenbelegung im Fenster:
    Rechteck ziehen + ENTER      -> Zuschnitt auswählen (c = abbrechen)
    1..9                         -> Klasse zuweisen (Reihenfolge wie in config.POSE_CLASSES)
    0                            -> Zuschnitt verwerfen
    n                            -> nächstes Bild
    u                            -> letzten Zuschnitt rückgängig machen
    q / ESC                      -> beenden (Fortschritt ist bereits gespeichert)
"""
from __future__ import annotations

import csv
import getpass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from robotpose.data.preprocess import read_image, write_image

Box = tuple[int, int, int, int]  # x, y, w, h  (Pixel, Originalbild)

MANIFEST_FIELDS = ["crop_path", "source_path", "label", "x", "y", "w", "h", "labeler", "timestamp"]


def clip_box(box: Box, shape: tuple[int, ...]) -> Box:
    h_img, w_img = shape[:2]
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w_img, x + w), min(h_img, y + h)
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def expand_box(box: Box, factor: float, shape: tuple[int, ...]) -> Box:
    """Box um `factor` vergrößern (z. B. 1.1 = 10 % Rand), damit nichts vom Arm abgeschnitten wird."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    nw, nh = w * factor, h * factor
    return clip_box((int(round(cx - nw / 2)), int(round(cy - nh / 2)), int(round(nw)), int(round(nh))), shape)


def crop_roi(img: np.ndarray, box: Box) -> np.ndarray:
    x, y, w, h = clip_box(box, img.shape)
    if w == 0 or h == 0:
        raise ValueError(f"Leere ROI: {box}")
    return img[y : y + h, x : x + w].copy()


def fit_to_screen(img: np.ndarray, max_w: int = 1400, max_h: int = 850) -> tuple[np.ndarray, float]:
    """Verkleinert nur zur Anzeige; Rückgabe (Bild, Skalierungsfaktor)."""
    h, w = img.shape[:2]
    scale = min(1.0, max_w / w, max_h / h)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def append_manifest_rows(manifest_path: Path, rows: Sequence[dict]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not manifest_path.exists()
    with open(manifest_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new_file:
            w.writeheader()
        w.writerows(rows)


class ManualRoiLabeler:
    """Interaktives Werkzeug: Bilder durchgehen, Rechtecke ziehen, Klasse per Taste vergeben."""

    def __init__(
        self,
        classes: list[str],
        out_root: str | Path,
        manifest_path: str | Path,
        margin: float = 1.05,
        propose_boxes: Callable[[np.ndarray], list[Box]] | None = None,
        labeler: str | None = None,
    ) -> None:
        if len(classes) > 9:
            raise ValueError("Maximal 9 Klassen (Tasten 1-9).")
        self.classes = classes
        self.out_root = Path(out_root)
        self.manifest_path = Path(manifest_path)
        self.margin = margin
        self.propose_boxes = propose_boxes
        self.labeler = labeler or getpass.getuser()
        self.window = "ROI-Labeler  (ENTER=Box, 1-9=Klasse, 0=verwerfen, n=weiter, u=undo, q=Ende)"

    # -- Hilfen -------------------------------------------------------------
    def _legend(self) -> str:
        return "   ".join(f"{i + 1}={c}" for i, c in enumerate(self.classes))

    def _next_crop_index(self, group: str) -> int:
        existing = list(self.out_root.rglob(f"{group}__*.*"))
        return len(existing) + 1

    def _save_crop(self, img: np.ndarray, box: Box, label: str, source: Path) -> dict:
        group = source.stem
        k = self._next_crop_index(group)
        crop = crop_roi(img, expand_box(box, self.margin, img.shape))
        crop_path = self.out_root / label / f"{group}__{k}.jpg"
        write_image(crop_path, crop)
        x, y, w, h = box
        row = {
            "crop_path": crop_path.as_posix(),
            "source_path": source.as_posix(),
            "label": label,
            "x": x, "y": y, "w": w, "h": h,
            "labeler": self.labeler,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        append_manifest_rows(self.manifest_path, [row])
        return row

    def _ask_label(self, crop: np.ndarray) -> str | None:
        """Zeigt den Zuschnitt und wartet auf eine Zifferntaste. None = verwerfen."""
        disp, _ = fit_to_screen(crop, 500, 500)
        cv2.imshow("Zuschnitt - Klasse waehlen", disp)
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord("0"):
                cv2.destroyWindow("Zuschnitt - Klasse waehlen")
                return None
            if ord("1") <= key <= ord("9"):
                idx = key - ord("1")
                if idx < len(self.classes):
                    cv2.destroyWindow("Zuschnitt - Klasse waehlen")
                    return self.classes[idx]
            print("Taste 1-%d für Klasse, 0 = verwerfen. Legende: %s" % (len(self.classes), self._legend()))

    # -- Hauptschleife --------------------------------------------------------
    def run(self, image_paths: Sequence[str | Path]) -> int:
        """Gibt die Anzahl gespeicherter Zuschnitte zurück."""
        print("Legende:", self._legend())
        saved_total = 0
        for i, p in enumerate(image_paths):
            p = Path(p)
            img = read_image(p)
            disp, scale = fit_to_screen(img)
            pending: list[Box] = list(self.propose_boxes(img)) if self.propose_boxes else []
            saved_here: list[Path] = []
            print(f"[{i + 1}/{len(image_paths)}] {p.name}  ({len(pending)} Vorschläge)")

            while True:
                canvas = disp.copy()
                cv2.putText(canvas, f"{p.name}  gespeichert: {len(saved_here)}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if pending:
                    box = pending.pop(0)
                else:
                    sel = cv2.selectROI(self.window, canvas, showCrosshair=True, fromCenter=False)
                    if sel == (0, 0, 0, 0):
                        # Abbruch mit 'c' -> Steuerbefehl abfragen
                        key = cv2.waitKey(0) & 0xFF
                        if key in (ord("q"), 27):
                            cv2.destroyAllWindows()
                            return saved_total
                        if key == ord("u") and saved_here:
                            last = saved_here.pop()
                            last.unlink(missing_ok=True)
                            print("  rückgängig:", last.name)
                            continue
                        break  # 'n' oder beliebige Taste -> nächstes Bild
                    x, y, w, h = sel
                    box = (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
                try:
                    crop = crop_roi(img, box)
                except ValueError:
                    continue
                label = self._ask_label(crop)
                if label is None:
                    continue
                row = self._save_crop(img, box, label, p)
                saved_here.append(Path(row["crop_path"]))
                saved_total += 1
                print(f"  -> {label}: {row['crop_path']}")
        cv2.destroyAllWindows()
        return saved_total


def boxes_from_background_subtraction(img: np.ndarray, min_area_frac: float = 0.02) -> list[Box]:
    """Einfacher, erlaubter ROI-Vorschlag ohne fremde KI: größte zusammenhängende Vordergrund-Fläche.

    Funktioniert nur bei ruhigem, einfarbigem Hintergrund (z. B. Laborwand). Dient als Beispiel,
    wie `propose_boxes` aussehen kann; kann durch einen YOLO-Aufruf ersetzt werden.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_frac * img.shape[0] * img.shape[1]
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return [tuple(int(v) for v in b) for b in boxes[:3]]  # type: ignore[misc]
