"""Merkmale (Features) aus einer Bewegungsbahn - die Brücke zwischen Video und Klassifikator (Teil 2).

Eingabe: Bahn des Werkzeugpunkts (TCP) als Punktfolge (N, 2) in Pixeln, z. B. aus tracking.py.
Ausgabe: wenige, aussagekräftige Zahlen, die die FORM und das TEMPO der Bewegung beschreiben.

Warum Merkmale statt Rohpunkte? Bahnen sind unterschiedlich lang, liegen an verschiedenen Stellen
im Bild und sind unterschiedlich groß. Die Merkmale unten sind unabhängig von Lage, Größe und Länge
(Normierung), so dass ein kleiner Datensatz aus dem Labor reicht.

Erwartung je Klasse (so argumentiert man später in der Ausarbeitung):
    LIN (gerade Linie)  straightness ~ 1, line_residual ~ 0, heading_change_total ~ 0
    CIRC (Kreisbahn)    circle_residual klein, heading_change_total groß & gleichmäßig (curvature_std klein)
    PTP                 gekrümmt, aber weder Linie noch Kreis (beide Residuen mittel), Krümmung variiert,
                        typisch glockenförmiges Tempo (ein Geschwindigkeitsmaximum)
    sonstiges           Stillstand, Zickzack, Stop-and-go: sehr kurze Pfade, viele Richtungswechsel,
                        mehrere Geschwindigkeitsmaxima
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES: list[str] = [
    "straightness",          # Luftlinie / Pfadlänge           (1 = perfekt gerade)
    "line_residual",         # RMS-Abstand zur besten Geraden / Pfadlänge
    "circle_residual",       # RMS-Abweichung vom besten Kreis / Radius
    "circle_radius_rel",     # Kreisradius / Pfadlänge          (groß = fast gerade)
    "arc_fraction",          # überstrichener Kreiswinkel / 2pi (bei Kreisbahnen > 0.1)
    "heading_change_total",  # Summe |Richtungsänderung| in rad (gerade ~ 0, Kreis groß)
    "heading_change_std",    # Gleichmäßigkeit der Richtungsänderung (Kreis klein, PTP größer)
    "curvature_mean",        # mittlere Krümmung · Pfadlänge     (skalenfrei)
    "curvature_std",         # Streuung der Krümmung · Pfadlänge
    "speed_cv",              # Variationskoeffizient der Geschwindigkeit (gleichmäßig ~ 0)
    "n_speed_peaks",         # Anzahl Geschwindigkeitsmaxima    (PTP/LIN/CIRC ~ 1, Stop-and-go > 1)
    "direction_reversals",   # Anzahl abrupter Richtungsumkehrungen (> 120°)
    "path_length_rel",       # Pfadlänge / Diagonale der Bounding Box (Zickzack groß)
    "extent_ratio",          # kleine/große Hauptachse der Punktwolke (Linie ~ 0, Kreis ~ 1)
]


def smooth(points: np.ndarray, window: int = 5) -> np.ndarray:
    """Gleitender Mittelwert gegen Tracking-Zittern (window ungerade, 1 = aus)."""
    pts = np.asarray(points, dtype=float)
    if window <= 1 or len(pts) < window:
        return pts
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(pts, ((pad, pad), (0, 0)), mode="edge")
    return np.column_stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(pts.shape[1])])


def resample(points: np.ndarray, n: int = 50) -> np.ndarray:
    """Bahn auf n Punkte mit gleichem Bogenlängen-Abstand umrechnen (macht Bahnen vergleichbar)."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return np.repeat(pts[:1], n, axis=0) if len(pts) else np.zeros((n, 2))
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] == 0:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, pts[:, j]) for j in range(pts.shape[1])])


def fit_line_residual(pts: np.ndarray) -> tuple[float, float]:
    """Beste Gerade via PCA. Rückgabe: (RMS-Abstand zur Geraden, Verhältnis kleine/große Hauptachse)."""
    c = pts - pts.mean(axis=0)
    cov = c.T @ c / max(len(pts) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    direction = vecs[:, -1]
    dist = c @ np.array([-direction[1], direction[0]])
    extent_ratio = float(np.sqrt(max(vals[0], 0) / max(vals[-1], 1e-12)))
    return float(np.sqrt(np.mean(dist ** 2))), extent_ratio


def fit_circle(pts: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Algebraischer Kreisfit (Kåsa). Rückgabe: (Mittelpunkt, Radius, RMS-Radialresiduum)."""
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return pts.mean(axis=0), np.inf, np.inf
    cx, cy = sol[0], sol[1]
    r2 = sol[2] + cx ** 2 + cy ** 2
    if r2 <= 0:
        return np.array([cx, cy]), np.inf, np.inf
    r = float(np.sqrt(r2))
    resid = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
    return np.array([cx, cy]), r, float(np.sqrt(np.mean(resid ** 2)))


def _count_peaks(v: np.ndarray, min_prominence: float = 0.25) -> int:
    """Zählt Geschwindigkeitsmaxima mit Hysterese: ein Maximum zählt erst, wenn die Kurve danach wieder
    um mindestens `min_prominence`·(max-min) fällt. So zählen Zittern/Rauschen nicht als Spitzen."""
    if len(v) < 3:
        return 1 if len(v) else 0
    vmax, vmin = float(v.max()), float(v.min())
    if vmax <= 0 or (vmax - vmin) / vmax < 0.1:
        return 1  # nahezu konstante Geschwindigkeit
    thr = min_prominence * (vmax - vmin)
    peaks, looking_for_drop = 0, False
    cur_max = cur_min = float(v[0])
    for x in v[1:]:
        if looking_for_drop:
            if x > cur_max:
                cur_max = x
            elif cur_max - x > thr:
                peaks, looking_for_drop, cur_min = peaks + 1, False, x
        else:
            if x < cur_min:
                cur_min = x
            elif x - cur_min > thr:
                looking_for_drop, cur_max = True, x
    return max(1, peaks)


def trajectory_features(points: np.ndarray, fps: float = 30.0, smooth_window: int = 5, n_resample: int = 50) -> dict[str, float]:
    """Berechnet alle FEATURE_NAMES für eine Bahn. Liefert bei (nahezu) Stillstand sinnvolle Werte für 'sonstiges'."""
    raw = np.asarray(points, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError("points muss die Form (N, 2) haben")
    if len(raw) < 3:
        return {name: 0.0 for name in FEATURE_NAMES}

    pts_t = smooth(raw, smooth_window)                     # zeitlich äquidistant (für Geschwindigkeit)
    seg = np.linalg.norm(np.diff(pts_t, axis=0), axis=1)
    path_len = float(seg.sum())
    chord = float(np.linalg.norm(pts_t[-1] - pts_t[0]))
    bbox_diag = float(np.linalg.norm(pts_t.max(axis=0) - pts_t.min(axis=0)))

    if path_len < 1e-6:                                     # Stillstand
        f = {name: 0.0 for name in FEATURE_NAMES}
        f["straightness"] = 1.0
        f["n_speed_peaks"] = 0.0
        return f

    pts = resample(pts_t, n_resample)                      # räumlich äquidistant (für Form)
    d = np.diff(pts, axis=0)
    headings = np.arctan2(d[:, 1], d[:, 0])
    dtheta = np.diff(np.unwrap(headings))
    step = path_len / (n_resample - 1)
    curvature = dtheta / max(step, 1e-9)

    line_rms, extent_ratio = fit_line_residual(pts)
    _, radius, circle_rms = fit_circle(pts)
    arc_fraction = (path_len / (2 * np.pi * radius)) if np.isfinite(radius) and radius > 0 else 0.0

    speed = seg * fps
    speed_s = smooth(speed[:, None], 5)[:, 0] if len(speed) >= 5 else speed
    speed_cv = float(speed.std() / speed.mean()) if speed.mean() > 0 else 0.0

    raw_d = np.diff(pts_t, axis=0)
    raw_head = np.arctan2(raw_d[:, 1], raw_d[:, 0])
    raw_dtheta = np.abs(np.angle(np.exp(1j * np.diff(raw_head))))
    reversals = int(np.sum(raw_dtheta > np.deg2rad(120)))

    return {
        "straightness": chord / path_len,
        "line_residual": line_rms / path_len,
        "circle_residual": float(min(circle_rms / radius, 10.0)) if np.isfinite(radius) and radius > 0 else 10.0,
        "circle_radius_rel": float(min(radius / path_len, 100.0)) if np.isfinite(radius) else 100.0,
        "arc_fraction": float(min(arc_fraction, 2.0)),
        "heading_change_total": float(np.abs(dtheta).sum()),
        "heading_change_std": float(dtheta.std()),
        "curvature_mean": float(np.abs(curvature).mean() * path_len),
        "curvature_std": float(curvature.std() * path_len),
        "speed_cv": speed_cv,
        "n_speed_peaks": float(_count_peaks(speed_s)),
        "direction_reversals": float(reversals),
        "path_length_rel": path_len / max(bbox_diag, 1e-9),
        "extent_ratio": extent_ratio,
    }


def features_to_vector(f: dict[str, float]) -> np.ndarray:
    return np.array([f[name] for name in FEATURE_NAMES], dtype=float)


def trajectory_to_vector(points: np.ndarray, fps: float = 30.0, **kw) -> np.ndarray:
    return features_to_vector(trajectory_features(points, fps, **kw))
