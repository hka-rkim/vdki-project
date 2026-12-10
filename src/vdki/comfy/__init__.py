"""Step 2: turn MuJoCo viewports into realistic photos via a local ComfyUI server (FLUX 3 Klein).

ComfyUI is a separate program (~/ComfyUI, own venv). We only talk to it over HTTP/WebSocket:
    server.py     find or start/stop the ComfyUI server
    client.py     upload images, queue workflows, stream progress, download results
    photo.py      viewport_to_photo(): fill the edit workflow and run it
    workflows/    workflow templates in ComfyUI's API format
"""

from vdki.comfy.client import ComfyClient
from vdki.comfy.photo import output_size, viewport_to_photo
from vdki.comfy.server import comfy_server

__all__ = ["ComfyClient", "comfy_server", "output_size", "viewport_to_photo"]
