from dataclasses import asdict

import lightning
import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from vdki.learning.models import BaselineCNN

from .config import TrainingConfig


class PoseClassifier(lightning.LightningModule):
    def __init__(self, config: TrainingConfig) -> None:
        super().__init__()
        self.save_hyperparameters(asdict(config))
        self.config = config
        self.model = BaselineCNN(**asdict(config.model))

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        return self.model(images.float() / 127.5 - 1)

    def _step(self, batch: tuple[Tensor, Tensor], stage: str) -> Tensor:
        images, labels = batch
        elbow, wrist = self(images)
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
            batch_size=len(images),
        )
        return loss

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> None:
        self._step(batch, "val")

    def configure_optimizers(self) -> torch.optim.AdamW:
        return torch.optim.AdamW(self.parameters(), **asdict(self.config.optimizer))
