"""YAML fields used by image generation and prompt sampling."""

from typing import TypedDict


class GenerationSettings(TypedDict, total=False):
    backend: str
    steps: int
    unet: str
    clip: str
    vae: str
    ref_megapixels: float
    megapixels: float
    denoise: float
    retry_denoise: list[float]
    init: str
    tight_init: bool
    mount_denoise: float
    robot_denoise: float
    feather: int
    erode_robot: bool
    controlnet: str
    strength: float


class PromptConfig(TypedDict):
    seed: int
    generation: GenerationSettings
    mount: dict[str, list[str]]
    variables: dict[str, list[str]]
    template: str
    tool: dict[str, list[str]]
    address: str
    comfy_dir: str
