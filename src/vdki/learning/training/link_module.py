"""Training of the link pose model: classes, 2D keypoints and 3D link directions together."""

from dataclasses import asdict

import lightning
import torch
from torch import Tensor

from vdki.learning.models.dinov2_links import WRIST_INDEX, DinoLinkModel
from vdki.learning.models.link_geometry import classify_links

from .config import TrainingConfig
from .link_data import split_targets
from .losses import classification_loss, keypoint_loss, link_loss

WRIST_CENTER_JITTER = 0.03  # relative to the crop, imitates errors of the predicted wrist


class LinkPoseClassifier(lightning.LightningModule):
    def __init__(self, config: TrainingConfig, *, initialize: bool = True) -> None:
        super().__init__()
        if config.use_class_weights:
            raise ValueError("The link pose model does not support class weights")
        self.save_hyperparameters(asdict(config))
        self.config = config
        self.model = DinoLinkModel(
            config.model.dropout,
            initialize and config.model.pretrained,
            unfreeze_blocks=config.model.unfreeze_blocks,
            wrist_view=config.model.wrist_view,
        )

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        prediction = self.model(inputs)
        return prediction.elbow, prediction.wrist

    def _step(self, batch: tuple[Tensor, Tensor, Tensor], stage: str) -> Tensor:
        images, targets, labels = batch
        keypoints, links = split_targets(targets)
        training = stage == "train"
        centers = None
        if training and self.config.model.wrist_view:
            wrist = keypoints[:, WRIST_INDEX]
            centers = wrist + WRIST_CENTER_JITTER * torch.randn_like(wrist)
        output = self.model(images, centers)
        smoothing = self.config.label_smoothing if training else 0.0
        gamma = self.config.focal_gamma if training else 0.0
        loss = (
            classification_loss(output.elbow, labels[:, 0], smoothing=smoothing, gamma=gamma)
            + classification_loss(output.wrist, labels[:, 1], smoothing=smoothing, gamma=gamma)
        ) / 2
        correct = torch.stack((output.elbow.argmax(1), output.wrist.argmax(1)), dim=1) == labels
        rule_correct = classify_links(output.links) == labels
        angles = torch.rad2deg(torch.acos((output.links * links).sum(dim=-1).clamp(-1, 1)))
        points_loss = keypoint_loss(output.heatmaps, output.keypoints, keypoints)
        directions_loss = link_loss(output.links, links)
        metrics = {
            f"{stage}/loss": loss,
            f"{stage}/elbow_acc": correct[:, 0].float().mean(),
            f"{stage}/wrist_acc": correct[:, 1].float().mean(),
            f"{stage}/pose_acc": correct.all(dim=1).float().mean(),
            f"{stage}/rule_elbow_acc": rule_correct[:, 0].float().mean(),
            f"{stage}/rule_wrist_acc": rule_correct[:, 1].float().mean(),
            f"{stage}/rule_pose_acc": rule_correct.all(dim=1).float().mean(),
            f"{stage}/upper_arm_error_deg": angles[:, 0].mean(),
            f"{stage}/forearm_error_deg": angles[:, 1].mean(),
            f"{stage}/flange_error_deg": angles[:, 2].mean(),
            f"{stage}/keypoint_loss": points_loss,
        }
        self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=len(images))
        if not training:
            return loss
        return loss + self.config.link_loss_weight * directions_loss + self.config.keypoint_loss_weight * points_loss

    def training_step(self, batch: tuple[Tensor, Tensor, Tensor], batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[Tensor, Tensor, Tensor], batch_idx: int) -> None:
        self._step(batch, "val")

    def configure_optimizers(self) -> torch.optim.AdamW:
        optimizer = self.config.optimizer
        backbone = [p for p in self.model.backbone.parameters() if p.requires_grad]
        heads = [p for name, p in self.model.named_parameters() if not name.startswith("backbone.")]
        groups = [{"params": heads, "lr": optimizer.head_lr or optimizer.lr}]
        if backbone:
            groups.append({"params": backbone, "lr": optimizer.lr})
        return torch.optim.AdamW(groups, lr=optimizer.lr, weight_decay=optimizer.weight_decay)
