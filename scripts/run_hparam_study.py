"""Hyperparameter-Studie (Aufgabe 1.6): mehrere Varianten einer Basis-Konfiguration nacheinander trainieren.

Prinzip "ein Parameter nach dem anderen" (One-Factor-at-a-Time): Nur so kann man sagen, WELCHE Änderung
WAS bewirkt hat. Jede Variante wird vollständig protokolliert - auch die schlechteren (ausdrücklich gefordert!).

Variante A - eine Parameterreihe direkt auf der Kommandozeile:
    python scripts/run_hparam_study.py experiments/configs/cnn_baseline.yaml \
        --param training.learning_rate --values 0.01 0.001 0.0001

Variante B - Studienplan als YAML (siehe experiments/configs/study_cnn_beispiel.yaml):
    python scripts/run_hparam_study.py experiments/configs/cnn_baseline.yaml --study experiments/configs/study_cnn_beispiel.yaml

Am Ende wird eine Vergleichstabelle gedruckt; alles steht zusätzlich in experiments/runs/summary.csv.
"""
import _bootstrap  # noqa: F401
import argparse

import yaml

from robotpose.training.experiment import deep_update, load_config, set_by_dotted_key
from robotpose.training.train import run_training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base_config")
    ap.add_argument("--param", help="Punkt-Notation, z. B. training.batch_size")
    ap.add_argument("--values", nargs="+", help="Werte (YAML-Syntax), z. B. 16 32 64")
    ap.add_argument("--study", help="YAML mit Liste 'variants: [{name:..., notes:..., set: {key: value}}]'")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    base = load_config(args.base_config)
    variants: list[dict] = []
    if args.param and args.values:
        short = args.param.split(".")[-1]
        for v in args.values:
            val = yaml.safe_load(v)
            variants.append({"name": f"{base['name']}__{short}={v}", "set": {args.param: val},
                             "notes": f"{args.param} = {v} (Basis: {base['name']})"})
    if args.study:
        with open(args.study, encoding="utf-8") as f:
            plan = yaml.safe_load(f) or {}
        for var in plan.get("variants", []):
            variants.append(var)
    if not variants:
        raise SystemExit("Nichts zu tun: --param/--values oder --study angeben.")

    results = []
    for i, var in enumerate(variants, 1):
        cfg = base
        for key, val in (var.get("set") or {}).items():
            cfg = set_by_dotted_key(cfg, key, val)
        if var.get("update"):
            cfg = deep_update(cfg, var["update"])
        cfg["name"] = var.get("name", f"{base['name']}__v{i}")
        cfg["notes"] = var.get("notes", "")
        print(f"\n########## Variante {i}/{len(variants)}: {cfg['name']} ##########")
        m = run_training(cfg, verbose=0 if args.quiet else 1)
        results.append((cfg["name"], m["val"]["accuracy"], m["val"]["macro_f1"],
                        m.get("test", {}).get("accuracy"), m["history_info"].get("epochs_trained"), m["train_time_s"]))

    print("\n==================== Übersicht ====================")
    print(f"{'Lauf':<45}{'val_acc':>9}{'val_F1':>9}{'test_acc':>10}{'Epochen':>9}{'Zeit[s]':>9}")
    for name, va, vf, ta, ep, t in results:
        ta_s = f"{ta:.3f}" if ta is not None else "-"
        print(f"{name:<45}{va:>9.3f}{vf:>9.3f}{ta_s:>10}{ep!s:>9}{t:>9.0f}")
    print("Alle Details: experiments/runs/summary.csv")


if __name__ == "__main__":
    main()
