"""Build the unified synthetic photo dataset."""

import argparse

from vdki.dataset.synthetic import consolidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    consolidate(args.runs, args.seed)
