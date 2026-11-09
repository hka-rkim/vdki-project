"""Tabellen für die Ausarbeitung aus den Protokollen erzeugen (Markdown, direkt kopierbar).

    python scripts/make_report_tables.py                 # schreibt report/tabellen_auto.md
    python scripts/make_report_tables.py --sort val_acc  # nach Spalte sortieren

Quellen: experiments/runs/summary.csv (Teil 1), experiments/runs_motion/summary.csv (Teil 2), data/splits/*/summary.json
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from robotpose.config import EXPERIMENTS_DIR, PROJECT_ROOT, RUNS_DIR, SPLITS_DIR
from robotpose.data.split import format_summary


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row.values) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sort", default=None, help="Spalte zum Sortieren der Teil-1-Tabelle, z. B. val_acc")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "report" / "tabellen_auto.md"))
    args = ap.parse_args()

    parts: list[str] = ["# Automatisch erzeugte Tabellen\n", "_Quelle: experiments/*/summary.csv, data/splits/*/summary.json_\n"]

    for sdir in sorted(SPLITS_DIR.glob("*/summary.json")):
        parts.append(f"\n## Dateneigenschaften - Split `{sdir.parent.name}`\n")
        parts.append(format_summary(json.loads(sdir.read_text(encoding="utf-8"))))

    s1 = RUNS_DIR / "summary.csv"
    if s1.exists():
        df = pd.read_csv(s1)
        if args.sort and args.sort in df.columns:
            df = df.sort_values(args.sort, ascending=False)
        parts.append("\n## Teil 1 - eigenes CNN: alle Läufe\n")
        cols = ["name", "conv_blocks", "dense_units", "kernel_size", "activation", "dropout", "augmentation",
                "optimizer", "learning_rate", "batch_size", "loss", "epochs_trained", "best_epoch",
                "val_acc", "val_macro_f1", "test_acc", "train_time_s", "notes"]
        parts.append(df_to_md(df[df["model_type"] == "cnn"][[c for c in cols if c in df.columns]]))
        parts.append("\n## Teil 1 - Transfer Learning: alle Läufe\n")
        cols_tl = ["name", "base_model", "dense_units", "dropout", "augmentation", "optimizer", "learning_rate",
                   "batch_size", "fine_tuning", "epochs_trained", "best_epoch", "val_acc", "val_macro_f1", "test_acc",
                   "params_total", "train_time_s", "notes"]
        parts.append(df_to_md(df[df["model_type"] == "transfer"][[c for c in cols_tl if c in df.columns]]))

    s2 = EXPERIMENTS_DIR / "runs_motion" / "summary.csv"
    if s2.exists():
        parts.append("\n## Teil 2 - Bewegungsklassifikation: alle Läufe\n")
        parts.append(df_to_md(pd.read_csv(s2)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("geschrieben:", out)


if __name__ == "__main__":
    main()
