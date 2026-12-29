from dataclasses import asdict

import lightning
import torch
from torch import Tensor
from torch.nn.functional import cross_entropy, smooth_l1_loss

from vdki.learning.models import build_model
from vdki.learning.models.dinov2_keypoints import DinoKeypointModel

from .config import TrainingConfig


def _classification_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    smoothing: float,
    gamma: float,
    weight: Tensor | None = None,
) -> Tensor:
    if gamma <= 0:
        return cross_entropy(logits, targets, weight=weight, label_smoothing=smoothing)
    ce = cross_entropy(logits, targets, weight=weight, reduction="none", label_smoothing=smoothing)
    pt = torch.exp(-cross_entropy(logits, targets, reduction="none"))
    return (((1.0 - pt) ** gamma) * ce).mean()


class PoseClassifier(lightning.LightningModule):
    elbow_weights: Tensor | None
    wrist_weights: Tensor | None

    def __init__(
        self,
        config: TrainingConfig,
        *,
        initialize: bool = True,
        elbow_weights: Tensor | None = None,
        wrist_weights: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(asdict(config))
        self.config = config
        self.model = build_model(
            config.model,
            initialize=initialize,
            predict_angles=config.angle_loss_weight > 0,
        )
        self.register_buffer("elbow_weights", elbow_weights, persistent=False)
        self.register_buffer("wrist_weights", wrist_weights, persistent=False)

    def forward(self, inputs: Tensor, keypoints: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if isinstance(self.model, DinoKeypointModel):
            if keypoints is None:
                raise ValueError("DinoKeypointModel requires keypoints input")
            return self.model.forward_with_keypoints(inputs, keypoints)
        return self.model(inputs)

    def _step(self, batch: tuple[Tensor, ...], stage: str) -> Tensor:
        angle_loss: Tensor | None = None
        match batch:
            case (inputs, extra, labels) if isinstance(self.model, DinoKeypointModel):
                elbow, wrist = self(inputs, extra)
            case (inputs, target_angles, labels) if self.config.angle_loss_weight > 0:
                elbow, wrist, pred_angles = self.model.forward_with_angles(inputs)
                angle_loss = smooth_l1_loss(pred_angles, target_angles)
            case (inputs, labels):
                elbow, wrist = self(inputs)
            case _:
                raise ValueError(f"Expected 2 or 3 tensors in batch, got {len(batch)}")
        smoothing = self.config.label_smoothing if stage == "train" else 0.0
        gamma = self.config.focal_gamma if stage == "train" else 0.0
        ew = self.elbow_weights if stage == "train" else None
        ww = self.wrist_weights if stage == "train" else None
        loss = (
            _classification_loss(elbow, labels[:, 0], smoothing=smoothing, gamma=gamma, weight=ew)
            + _classification_loss(wrist, labels[:, 1], smoothing=smoothing, gamma=gamma, weight=ww)
        ) / 2
        elbow_ok = elbow.argmax(1) == labels[:, 0]
        wrist_ok = wrist.argmax(1) == labels[:, 1]
        metrics: dict[str, Tensor] = {
            f"{stage}/loss": loss,
            f"{stage}/elbow_acc": elbow_ok.float().mean(),
            f"{stage}/wrist_acc": wrist_ok.float().mean(),
            f"{stage}/pose_acc": (elbow_ok & wrist_ok).float().mean(),
        }
        if angle_loss is not None:
            metrics[f"{stage}/angle_loss"] = angle_loss
        self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=len(inputs))
        if stage == "train" and angle_loss is not None:
            return loss + self.config.angle_loss_weight * angle_loss
        return loss

    def training_step(self, batch: tuple[Tensor, ...], batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[Tensor, ...], batch_idx: int) -> None:
        self._step(batch, "val")

    def configure_optimizers(self) -> torch.optim.AdamW:
        optimizer = self.config.optimizer
        if optimizer.head_lr is None:
            params = [p for p in self.parameters() if p.requires_grad]
            return torch.optim.AdamW(params, lr=optimizer.lr, weight_decay=optimizer.weight_decay)
        head_modules: list[torch.nn.Module] = [self.model.elbow_head, self.model.wrist_head]
        if self.model.neck is not None:
            head_modules.insert(0, self.model.neck)
        if self.model.angle_head is not None:
            head_modules.append(self.model.angle_head)
        backbone_params = [p for p in self.model.backbone.parameters() if p.requires_grad]
        head_params = [p for module in head_modules for p in module.parameters() if p.requires_grad]
        groups: list[dict[str, object]] = []
        if backbone_params:
            groups.append({"params": backbone_params})
        if head_params:
            groups.append({"params": head_params, "lr": optimizer.head_lr})
        return torch.optim.AdamW(groups, lr=optimizer.lr, weight_decay=optimizer.weight_decay)
