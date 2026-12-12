"""Shared on-disk data layout. Every step reads and writes through these helpers.

    data/
    ├── viewports/<run>/          step 1 (vdki.data_generation.simulation)
    │   ├── run.json              config the run was made with
    │   ├── 000001_rgb.png
    │   ├── 000001_mask.png       robot = 255, background = 0
    │   ├── 000001_depth.npy      float32, metres
    │   └── 000001.json           robot, joint angles, camera, 2D keypoints
    └── photos/<run>/             step 2 (vdki.data_generation.image_generation.comfy)
        ├── run.json
        ├── 000001.png
        └── 000001.json           prompt, seed, timing, link to the viewport

A sample is identified by (run, id); the id is the same in both folders.
"""

import json
import os
from pathlib import Path

from .models import Metadata

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("VDKI_DATA", PROJECT_ROOT / "data"))


def sample_id(index: int) -> str:
    return f"{index:06d}"


def viewport_dir(run: str) -> Path:
    return DATA_DIR / "viewports" / run


def photo_dir(run: str) -> Path:
    return DATA_DIR / "photos" / run


def viewport_files(run: str, sid: str) -> dict[str, Path]:
    d = viewport_dir(run)
    return {
        "rgb": d / f"{sid}_rgb.png",
        "mask": d / f"{sid}_mask.png",
        "mount_mask": d / f"{sid}_mount.png",  # pedestal / plate / table under the robot (may be empty)
        "depth": d / f"{sid}_depth.npy",
        "meta": d / f"{sid}.json",
    }


def photo_files(run: str, sid: str) -> dict[str, Path]:
    d = photo_dir(run)
    return {"image": d / f"{sid}.png", "meta": d / f"{sid}.json", "check": d / f"{sid}_check.json"}


def list_ids(run_dir: Path) -> list[str]:
    """All sample ids in a run folder (from the per-sample JSON files)."""
    return sorted(p.stem for p in run_dir.glob("[0-9]*.json"))


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def read_json(path: Path) -> Metadata:
    return json.loads(path.read_text())
