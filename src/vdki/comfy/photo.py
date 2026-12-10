"""viewport -> realistic photo with FLUX 3 Klein image edit."""

import json
import math
from pathlib import Path

from PIL import Image

from vdki.comfy.client import ComfyClient

WORKFLOWS = Path(__file__).parent / "workflows"
DEFAULT_UNET = "flux3-image-klein-int8-convrot.safetensors"


def output_size(image: Path, megapixels: float) -> tuple[int, int]:
    """Output size with the input's aspect ratio, ~`megapixels` MP, multiples of 16."""
    w, h = Image.open(image).size
    scale = math.sqrt(megapixels * 1024 * 1024 / (w * h))
    return round(w * scale / 16) * 16, round(h * scale / 16) * 16


def edit_workflow(reference: str, prompt: str, seed: int, width: int, height: int, steps: int = 16,
                  ref_megapixels: float = 1.0, unet: str = DEFAULT_UNET, prefix: str = "vdki") -> dict:
    """Fill the edit workflow template. `reference` is an image name already uploaded to ComfyUI."""
    wf = json.loads((WORKFLOWS / "flux3_klein_edit.json").read_text())
    wf["1"]["inputs"]["unet_name"] = unet
    wf["4"]["inputs"].update(width=width, height=height)
    wf["5"]["inputs"]["text"] = prompt
    wf["7"]["inputs"].update(width=width, height=height)
    wf["8"]["inputs"].update(seed=seed, steps=steps)
    wf["10"]["inputs"]["filename_prefix"] = prefix
    wf["11"]["inputs"]["image"] = reference
    wf["12"]["inputs"]["resolution.megapixels"] = ref_megapixels
    return wf


async def viewport_to_photo(client: ComfyClient, viewport: Path, prompt: str, seed: int, steps: int = 16,
                            megapixels: float = 1.0, ref_megapixels: float = 1.0,
                            unet: str = DEFAULT_UNET) -> bytes:
    """Turn a viewport image into a photo. Refer to the viewport as <ref_image_0> in `prompt`.
    Returns PNG bytes; the output keeps the viewport's aspect ratio."""
    width, height = output_size(viewport, megapixels)
    reference = await client.upload_image(viewport)
    wf = edit_workflow(reference, prompt, seed, width, height, steps, ref_megapixels, unet)
    return (await client.run(wf))[0]
