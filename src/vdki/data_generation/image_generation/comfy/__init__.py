"""Step 2: turn MuJoCo viewports into realistic photos via a local ComfyUI server
(FLUX 3 Klein or FLUX.2 Klein image edit, or Z-Image-Turbo + ControlNet).

ComfyUI is a separate program (~/ComfyUI, own venv). We only talk to it over HTTP/WebSocket:
    server.py     find or start/stop the ComfyUI server
    client.py     upload images, queue workflows, stream progress, download results
    photo.py      viewport_to_photo(): fill the edit workflow and run it
    workflows/    workflow templates in ComfyUI's API format
"""

from vdki.data_generation.image_generation.comfy.client import ComfyClient
from vdki.data_generation.image_generation.comfy.server import comfy_server

from .photo import (
    GenerationConfig,
    denoise_map,
    noise_background,
    output_size,
    relight_denoise_map,
    viewport_to_photo,
    viewport_to_photo_flux2,
)
from .zimage import ControlInputs, canny_control, depth_control, viewport_to_photo_zimage

__all__ = [
    "ControlInputs",
    "GenerationConfig",
    "ComfyClient",
    "canny_control",
    "comfy_server",
    "denoise_map",
    "depth_control",
    "noise_background",
    "output_size",
    "relight_denoise_map",
    "viewport_to_photo",
    "viewport_to_photo_flux2",
    "viewport_to_photo_zimage",
]
