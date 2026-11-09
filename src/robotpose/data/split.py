"""Aufteilung in Trainings-, Validierungs- und Testdaten (Dateneigenschaft für die Ausarbeitung).

Warum nicht einfach zufällig mischen?
    Aus EINEM Foto schneiden wir ggf. MEHRERE ROIs aus. Landen Zuschnitte desselben Fotos
    in Training UND Test, "kennt" das Netz das Testbild schon -> die Test-Genauigkeit lügt
    (Data Leakage). Deshalb wird nach `group` (= Quellbild) aufgeteilt.

Dateinamen-Konvention für Zuschnitte:  <quelle>__<nr>.png   z. B.  web_0012__1.png
    -> group = "web_0012". Ohne "__" ist der ganze Dateiname die Gruppe.

Erzeugt:  data/splits/<name>/{train,val,test}.csv  mit Spalten path,label,label_idx,group
(Pfade relativ zu DATA_DIR, damit sie bei jedem Teammitglied funktionieren).
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from robotpose.config import DATA_DIR, RANDOM_SEED
from robotpose.data.preprocess import list_images


def group_of(path: Path) -> str:
    stem = path.stem
    return stem.split("__")[0] if "__" in stem else stem


def collect_items(processed_root: str | Path, classes: list[str]) -> list[dict]:
    """Sammelt alle Bilder aus <root>/<klasse>/ als Dict-Liste."""
    processed_root = Path(processed_root)
    items: list[dict] = []
    for idx, cls in enumerate(classes):
        for p in list_images(processed_root / cls, recursive=False):
            try:
                rel = p.resolve().relative_to(DATA_DIR.resolve())
            except ValueError:
                rel = p.resolve()
            items.append({"path": rel.as_posix(), "label": cls, "label_idx": idx, "group": group_of(p)})
    return items


def grouped_stratified_split(
    items: list[dict],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = RANDOM_SEED,
) -> dict[str, list[dict]]:
    """Teilt gruppenweise auf und hält die Klassenverteilung je Split ungefähr gleich.

    Greedy: Gruppen werden gemischt und nacheinander dem Split zugeordnet, der - gemessen an
    seinem Soll - für die Klassen dieser Gruppe am stärksten unterbesetzt ist.
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios müssen sich zu 1 addieren"
    rng = np.random.default_rng(seed)
    split_names = ("train", "val", "test")

    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        groups[it["group"]].append(it)
    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    total_per_class = Counter(it["label"] for it in items)
    have: dict[str, Counter] = {s: Counter() for s in split_names}
    result: dict[str, list[dict]] = {s: [] for s in split_names}

    for g in group_keys:
        members = groups[g]
        cls_counts = Counter(m["label"] for m in members)
        best, best_score = None, None
        for s, r in zip(split_names, ratios):
            # Defizit: wie weit liegt der Split für diese Klassen unter seinem Soll?
            score = 0.0
            for cls, n in cls_counts.items():
                target = r * total_per_class[cls]
                score += (target - have[s][cls]) / max(target, 1e-9) * n
            if best_score is None or score > best_score:
                best, best_score = s, score
        result[best].extend(members)
        have[best].update(cls_counts)

    return result


def write_split(split: dict[str, list[dict]], out_dir: str | Path, classes: list[str]) -> dict:
    """Schreibt CSVs + eine summary.json mit der Klassenverteilung (direkt für die Ausarbeitung)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"classes": classes, "splits": {}}
    for name, rows in split.items():
        with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["path", "label", "label_idx", "group"])
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["path"]))
        dist = Counter(r["label"] for r in rows)
        summary["splits"][name] = {
            "n_images": len(rows),
            "n_groups": len({r["group"] for r in rows}),
            "per_class": {c: dist.get(c, 0) for c in classes},
        }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def read_split_csv(csv_path: str | Path) -> tuple[list[Path], np.ndarray]:
    """Liest eine Split-CSV -> (absolute Pfade, Label-Indizes)."""
    paths: list[Path] = []
    labels: list[int] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = Path(row["path"])
            paths.append(p if p.is_absolute() else DATA_DIR / p)
            labels.append(int(row["label_idx"]))
    return paths, np.asarray(labels, dtype=np.int64)


def format_summary(summary: dict) -> str:
    """Textliche Tabelle der Verteilung (kann 1:1 in die Ausarbeitung kopiert werden)."""
    classes = summary["classes"]
    lines = ["| Split | Bilder | Quellen | " + " | ".join(classes) + " |",
             "|---|---|---|" + "---|" * len(classes)]
    for name, s in summary["splits"].items():
        per = " | ".join(str(s["per_class"][c]) for c in classes)
        lines.append(f"| {name} | {s['n_images']} | {s['n_groups']} | {per} |")
    return "\n".join(lines)
