"""Describe robots and build repeatable generation prompts."""

from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image

from vdki.dataset.models import Metadata

from .config import PromptConfig

MIN_SATURATION = 0.35
DARK_THRESHOLD = 0.2
WHITE_THRESHOLD = 0.75
LIGHT_GREY_THRESHOLD = 0.5
PAINT_SATURATION = 0.3
MIN_PAINT_FRACTION = 0.25
TOP_DOWN_DEG = -28.0
ELEVATED_DEG = -12.0
EYE_LEVEL_DEG = 5.0
SMALL_ROBOT_REACH_M = 1.4
COBOT_SCENE_PROBABILITY = 0.80
INDUSTRIAL_COBOT_PROBABILITY = 0.20

MAKERS = {
    "fanuc": "FANUC",
    "kuka": "KUKA",
    "abb": "ABB",
    "ur": "Universal Robots",
    "yaskawa": "Yaskawa Motoman",
    "comau": "Comau",
    "staubli": "Staubli",
    "mecademic": "Mecademic",
    "addverb": "Addverb",
    "standardbots": "Standard Bots",
    "franka": "Franka Robotics",
}


def colour_name(rgb: NDArray[np.float64]) -> str:
    """Name of an rgb colour (0..1): hue ranges for saturated colours, brightness for greys."""
    import colorsys

    h, sat, v = colorsys.rgb_to_hsv(*rgb)
    if sat > MIN_SATURATION and v > DARK_THRESHOLD:
        for name, upper in (
            ("red", 0.04),
            ("orange", 0.11),
            ("yellow", 0.19),
            ("green", 0.45),
            ("blue", 0.72),
            ("purple", 0.92),
            ("red", 1.01),
        ):
            if h < upper:
                return name
    return (
        "white"
        if v > WHITE_THRESHOLD
        else "light grey"
        if v > LIGHT_GREY_THRESHOLD
        else "dark grey"
        if v > DARK_THRESHOLD
        else "black"
    )


def robot_description(robot: str, rgb: Image.Image, mask: NDArray[np.bool_]) -> str:
    """e.g. "yellow FANUC": maker from the config name, colour of the robot's main paint (median of the saturated
    pixels if they cover a quarter of the robot, else the median of all robot pixels)."""
    prefix = next((k for k in sorted(MAKERS, key=len, reverse=True) if robot.startswith(k)), robot.split("_")[0])
    px = np.asarray(rgb.convert("RGB"), float)[mask] / 255
    sat = px.max(1) - px.min(1)
    main = (
        np.median(px[sat > PAINT_SATURATION], 0)
        if (sat > PAINT_SATURATION).mean() > MIN_PAINT_FRACTION
        else np.median(px, 0)
    )
    return f"{colour_name(main)} {MAKERS.get(prefix, prefix)}"


def load_config(path: str) -> PromptConfig:
    """YAML config; `extends: other.yaml` (relative to this file) provides defaults for missing top-level keys."""
    cfg = yaml.safe_load(Path(path).read_text())
    if "extends" in cfg:
        base = load_config(str(Path(path).parent / cfg.pop("extends")))
        cfg = {**base, **cfg}
    return cfg


def view_angle_text(elevation_deg: float | None) -> str:
    """Natural camera pitch description matching MuJoCo's camera elevation (negative = looking down)."""
    if elevation_deg is None:
        return "Eye-level camera perspective."
    if elevation_deg < TOP_DOWN_DEG:
        return (
            "High-angle top-down photograph looking steeply down at the floor; only the floor "
            "is visible, no horizon or distant walls."
        )
    if elevation_deg < ELEVATED_DEG:
        return (
            "Slightly elevated camera angle looking gently downward at the robot on the "
            "floor, with the horizon in the upper third of the frame."
        )
    if elevation_deg <= EYE_LEVEL_DEG:
        return "Eye-level photograph with a horizontal camera perspective and the horizon near the middle of the frame."
    return "Low-angle photograph looking slightly upward at the robot against the tall factory hall."


def is_small_robot(vmeta: Metadata) -> bool:
    if vmeta.get("mount", {}).get("type") == "table":
        return True
    if "reach" in vmeta:
        return float(vmeta["reach"]) <= SMALL_ROBOT_REACH_M
    name = str(vmeta.get("robot", "")).lower()
    return any(
        k in name
        for k in (
            "ur3",
            "ur5",
            "ur10",
            "ur16",
            "meca500",
            "irb120",
            "irb1200",
            "crb15000",
            "lrmate",
            "crx",
            "er4",
            "racer",
            "tx2_60",
            "gp7",
            "gp12",
            "nex4",
            "syncro5",
            "franka",
            "lbr_iiwa",
        )
    )


def build_prompt(
    cfg: PromptConfig,
    rng: np.random.Generator,
    mount: str,
    robot: str = "",
    elevation_deg: float | None = None,
    tool: str = "none",
    is_small: bool = False,
) -> tuple[str, dict[str, str]]:
    """Fill the template: random entries of cfg["variables"], mount/tool text matching the viewport."""
    vars_cfg = cfg["variables"]
    choice = {k: str(rng.choice(v)) for k, v in vars_cfg.items() if k not in ("setting_cobot", "setting_big")}
    if "setting" not in choice and ("setting_cobot" in vars_cfg or "setting_big" in vars_cfg):
        cobot_list = vars_cfg.get("setting_cobot") or vars_cfg.get("setting_big")
        big_list = vars_cfg.get("setting_big") or vars_cfg.get("setting_cobot")
        # 80% domain-matched setting (cobot vs big industrial hall), 20% cross-domain for generalization
        use_cobot = (
            (rng.random() < COBOT_SCENE_PROBABILITY) if is_small else (rng.random() < INDUSTRIAL_COBOT_PROBABILITY)
        )
        settings = cobot_list if use_cobot else big_list
        if not settings:
            raise ValueError("Missing scene settings in prompt config")
        choice["setting"] = str(rng.choice(settings))
    choice["mount"] = str(rng.choice(cfg["mount"][mount]))
    if "{tool}" in cfg["template"]:
        tool_cfg = cfg.get("tool", {})
        tkey = tool if tool in tool_cfg else ("none" if tool == "none" else "gripper")
        choice["tool"] = str(rng.choice(tool_cfg[tkey])) if tkey in tool_cfg else ""
    if "{robot}" in cfg["template"]:
        choice["robot"] = robot
    if "{view_angle}" in cfg["template"]:
        choice["view_angle"] = view_angle_text(elevation_deg)
    return " ".join(cfg["template"].format(**choice).split()), choice
