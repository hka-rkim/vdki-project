"""Gemeinsamer Startcode für alle Skripte: macht `import robotpose` auch OHNE `pip install -e .` möglich."""
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # weniger TensorFlow-Geschwätz in der Konsole
os.environ.setdefault("MPLBACKEND", "Agg")           # Plots nur in Dateien schreiben (kein Fenster)
