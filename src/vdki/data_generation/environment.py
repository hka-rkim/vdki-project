"""Environment maps for the Filament renderer: Poly Haven HDRI panoramas (CC0) as cube maps.

MuJoCo only loads PNG/KTX textures, so the tonemapped (LDR) version of the panorama is used and split into the six
cube faces. It lights the scene (image-based lighting, reflections) and is drawn as the skybox.
"""

import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

CACHE = Path.home() / ".cache" / "vdki" / "hdri"
FACES = ["px", "nx", "py", "ny", "pz", "nz"]  # MuJoCo / OpenGL cube order: +x, -x, +y, -y, +z, -z


def equirect_to_cube(img: NDArray[np.uint8], size: int) -> list[NDArray[np.uint8]]:
    """Equirectangular panorama (image top = up) -> six cube faces for MuJoCo's z-up world."""
    a = (np.arange(size) + 0.5) / size * 2 - 1
    s, t = np.meshgrid(a, a)  # s: column left -> right, t: row top -> bottom
    one = np.ones_like(s)
    gl = {
        "px": (one, -t, -s),
        "nx": (-one, -t, s),
        "py": (s, one, t),
        "ny": (s, -one, -t),
        "pz": (s, -t, one),
        "nz": (-s, -t, -one),
    }  # OpenGL cube map directions (y up)
    h, w = img.shape[:2]
    faces = []
    for k in FACES:
        gx, gy, gz = gl[k]
        x, y, z = gx, -gz, gy  # OpenGL y-up -> MuJoCo z-up
        lon, lat = np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))
        mx = ((0.5 - lon / (2 * np.pi)) % 1.0) * w
        my = (0.5 - lat / np.pi) * h
        faces.append(
            cv2.remap(
                img,
                mx.astype(np.float32),
                my.astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_WRAP,
            )
        )
    return [face.astype(np.uint8, copy=False) for face in faces]


def ensure_envmap(name: str, size: int = 512) -> list[str]:
    """Paths of the six cube faces of Poly Haven HDRI `name`; downloads and converts it on first use."""
    paths = [CACHE / f"{name}_{size}_{k}.png" for k in FACES]
    if all(p.exists() for p in paths):
        return [str(p) for p in paths]
    CACHE.mkdir(parents=True, exist_ok=True)
    src = CACHE / f"{name}.jpg"
    if not src.exists():
        headers = {"User-Agent": "vdki-sim/1.0 (+https://github.com/vdki)"}
        req = urllib.request.Request(f"https://api.polyhaven.com/files/{name}", headers=headers)
        with urllib.request.urlopen(req) as r:
            url = json.load(r)["tonemapped"]["url"]
        req_img = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req_img) as r, open(src, "wb") as f:
            f.write(r.read())
    source = cv2.imread(str(src))
    if source is None:
        raise ValueError(f"Cannot decode panorama {src}")
    img = cv2.resize(source, (4 * size, 2 * size), interpolation=cv2.INTER_AREA).astype(np.uint8, copy=False)
    for p, face in zip(paths, equirect_to_cube(img, size), strict=True):
        cv2.imwrite(str(p), face)
    return [str(p) for p in paths]
