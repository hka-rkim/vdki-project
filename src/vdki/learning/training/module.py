from dataclasses import asdict

import lightning
import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from vdki.learning.models import build_model

from .config import TrainingConfig


class PoseClassifier(lightning.LightningModule):
    def __init__(self, config: TrainingConfig, *, initialize: bool = True) -> None:
        super().__init__()
        self.save_hyperparameters(asdict(config))
        self.config = config
        self.model = build_model(config.model, initialize=initialize)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        return self.model(inputs)

    def _step(self, batch: tuple[Tensor, Tensor], stage: str) -> Tensor:
        inputs, labels = batch
        elbow, wrist = self(inputs)
        loss = (cross_entropy(elbow, labels[:, 0]) + cross_entropy(wrist, labels[:, 1])) / 2
        elbow_ok = elbow.argmax(1) == labels[:, 0]
        wrist_ok = wrist.argmax(1) == labels[:, 1]
        self.log_dict(
            {
                f"{stage}/loss": loss,
                f"{stage}/elbow_acc": elbow_ok.float().mean(),
                f"{stage}/wrist_acc": wrist_ok.float().mean(),
                f"{stage}/pose_acc": (elbow_ok & wrist_ok).float().mean(),
            },
            on_step=False,
            on_epoch=True,
            batch_size=len(inputs),
        )
        return loss

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> None:
        self._step(batch, "val")

    def configure_optimizers(self) -> torch.optim.AdamW:
        optimizer = self.config.optimizer
        if optimizer.head_lr is None:
            return torch.optim.AdamW(self.parameters(), lr=optimizer.lr, weight_decay=optimizer.weight_decay)
        groups: list[dict[str, object]] = [
            {"params": self.model.backbone.parameters()},
            {"params": self.model.elbow_head.parameters(), "lr": optimizer.head_lr},
            {"params": self.model.wrist_head.parameters(), "lr": optimizer.head_lr},
        ]
        return torch.optim.AdamW(groups, lr=optimizer.lr, weight_decay=optimizer.weight_decay)
