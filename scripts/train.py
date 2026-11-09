"""Einen Trainingslauf starten (eigenes CNN oder Transfer Learning) - Konfiguration per YAML.

    python scripts/train.py experiments/configs/cnn_baseline.yaml
    python scripts/train.py experiments/configs/cnn_baseline.yaml --set training.learning_rate=0.0001 --name cnn_lr1e-4
    python scripts/train.py experiments/configs/tl_mobilenetv2.yaml --set fine_tuning.enabled=true

--set überschreibt beliebige Werte (Punkt-Notation). Werte werden als YAML gelesen: true, 0.001, [32,64], relu ...
Jeder Lauf wird vollständig unter experiments/runs/<zeit>_<name>/ protokolliert.
"""
import _bootstrap  # noqa: F401
import argparse

import yaml

from robotpose.training.experiment import load_config, set_by_dotted_key
from robotpose.training.train import run_training


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"--set erwartet key=value, nicht '{item}'")
        key, raw = item.split("=", 1)
        cfg = set_by_dotted_key(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="Pfad zur YAML-Konfiguration")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name", help="Name des Laufs überschreiben")
    ap.add_argument("--notes", help="Notiz: was wurde geändert und warum?")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.overrides)
    if args.name:
        cfg["name"] = args.name
    if args.notes:
        cfg["notes"] = args.notes
    run_training(cfg, verbose=0 if args.quiet else 1)


if __name__ == "__main__":
    main()
