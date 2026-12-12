"""Check that a generated photo still matches its viewport (FLUX must not move, zoom or reshape the robot).

SAM (Segment Anything) is prompted with the robot's bounding box and a few points inside the robot, both taken
from the MuJoCo mask, and segments the robot in the photo. Two numbers, both with a small pixel tolerance
(SAM's outlines are not pixel exact):
  recall     share of the MuJoCo robot that SAM finds in the photo -- drops when FLUX moved or shrank the robot
  precision  share of SAM's robot that lies on the MuJoCo robot -- drops when FLUX moved, enlarged or extended
             it. Pixels on the rendered mount (pedestal/table) do not count: SAM often includes them.
A photo is ok if both are high; otherwise its keypoint labels no longer fit and it must not be used.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

FLAT_STD_THRESHOLD = 3

SAM_MODEL = "facebook/sam-vit-base"


@dataclass
class Alignment:
    recall: float  # MuJoCo robot pixels within `tolerance` of the SAM mask
    precision: float  # SAM mask pixels (outside the mount) within `tolerance` of the MuJoCo robot
    iou: float  # plain IoU, for reference
    centroid_shift: float  # px between the two mask centroids

    def ok(self, min_recall: float = 0.95, min_precision: float = 0.9) -> bool:
        return self.recall >= min_recall and self.precision >= min_precision


def _dilate(mask: NDArray[np.bool_], px: int) -> NDArray[np.bool_]:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def compare(
    mask: NDArray[np.bool_], sam: NDArray[np.bool_], mount: NDArray[np.bool_] | None = None, tolerance: int = 6
) -> Alignment:
    """MuJoCo robot mask vs. SAM mask (same size); `tolerance` in pixels of that size."""
    if mount is not None:
        sam = sam & ~_dilate(mount, tolerance)
    # SAM sometimes adds detached blobs elsewhere in busy backgrounds (shelves, boxes of similar colour). Only parts
    # connected to the robot can be a deformed / grown robot; detached blobs say nothing about the alignment.
    n, labels = cv2.connectedComponents(sam.astype(np.uint8))
    touching = np.unique(labels[_dilate(mask, tolerance) & sam])
    sam = np.isin(labels, touching[touching > 0])
    rec = (mask & _dilate(sam, tolerance)).sum() / max(int(mask.sum()), 1)
    prec = (sam & _dilate(mask, tolerance)).sum() / max(int(sam.sum()), 1)
    iou = (mask & sam).sum() / max(int((mask | sam).sum()), 1)
    ys, xs = np.nonzero(mask)
    sy, sx = np.nonzero(sam)
    shift = float(np.hypot(sx.mean() - xs.mean(), sy.mean() - ys.mean())) if len(sx) else float("inf")
    return Alignment(float(rec), float(prec), float(iou), shift)


def _prompt_points(mask: NDArray[np.bool_], n: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """n points well inside the mask (far from its border), spread over the robot."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(dist >= max(2.0, np.percentile(dist[mask], 60)))
    if len(xs) == 0:
        ys, xs = np.nonzero(mask)
    idx = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
    return np.stack([xs[idx], ys[idx]], 1).astype(float)


def _load_sam() -> torch.nn.Module:
    from transformers import SamModel

    return SamModel.from_pretrained(SAM_MODEL)


class AlignmentChecker:
    def __init__(self, device: str | None = None, n_points: int = 6) -> None:
        from transformers import SamProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SamProcessor.from_pretrained(SAM_MODEL)
        self.model = _load_sam()
        self.model.to(self.device)
        self.model.eval()
        self.n_points = n_points

    @torch.no_grad()
    def check(
        self, photo: Image.Image, mask: NDArray[np.bool_], mount: NDArray[np.bool_] | None = None, seed: int = 0
    ) -> tuple[Alignment, NDArray[np.bool_]]:
        """photo: FLUX output (any size, ~ same aspect ratio as the viewport, it is resized to it);
        mask / mount: (H, W) bool MuJoCo robot and mount masks."""
        h, w = mask.shape
        photo = photo.convert("RGB").resize((w, h))
        ys, xs = np.nonzero(mask)
        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        pts = _prompt_points(mask, self.n_points, np.random.default_rng(seed))
        inputs = self.processor(
            photo,
            input_boxes=[[box]],
            input_points=[[pts.tolist()]],
            input_labels=[[[1] * len(pts)]],
            return_tensors="pt",
        ).to(self.device)
        out = self.model(**inputs, multimask_output=True)
        masks = self.processor.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
        )[0][0]
        best = int(out.iou_scores[0, 0].argmax())  # SAM's own confidence, not the IoU with our mask
        sam = masks[best].numpy().astype(bool)
        return compare(mask, sam, mount), sam


def background_flatness(photo: Image.Image, keep: NDArray[np.bool_], margin: int = 15) -> float:
    """Share of the background (everything at least `margin` px away from robot and mount) without texture.
    A real environment has structure almost everywhere; ~0.85+ means FLUX left the plain viewport floor and
    background more or less as they were (happens with low img2img denoise)."""
    h, w = keep.shape
    gray = np.asarray(photo.convert("L").resize((w, h)), np.float32)
    bg = ~_dilate(keep, margin)
    mu = cv2.blur(gray, (9, 9))
    sd = np.sqrt(np.maximum(cv2.blur(gray * gray, (9, 9)) - mu * mu, 0))
    return float((sd[bg] < FLAT_STD_THRESHOLD).mean()) if bg.any() else 0.0
