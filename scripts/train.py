"""Train a two-head baseline on robot-disjoint manifest splits."""

from pathlib import Path

import hydra
import lightning
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, Logger, WandbLogger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from vdki.learning.training.config import TrainingConfig
from vdki.learning.training.data import load_crops, read_splits
from vdki.learning.training.module import PoseClassifier


@hydra.main(version_base="1.3", config_path="../configs/training", config_name="training")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(TrainingConfig), cfg))
    if not isinstance(config, TrainingConfig) or config.tracking not in {"offline", "online", "disabled"}:
        raise ValueError("Expected training config with tracking=offline, online or disabled")
    output = Path(HydraConfig.get().runtime.output_dir)
    lightning.seed_everything(config.seed, workers=True)
    torch.set_num_threads(4)
    splits = read_splits(config.dataset.run)
    loaders = {}
    for split, samples in splits.items():
        print(f"Loading {len(samples)} {split} images", flush=True)
        loaders[split] = DataLoader(
            load_crops(samples, config.dataset), batch_size=config.batch_size, shuffle=split == "train"
        )
    csv = CSVLogger(str(output), name="csv", version="")
    loggers: list[Logger] = [csv]
    if config.tracking != "disabled":
        loggers.append(
            WandbLogger(
                project=config.project,
                entity=config.entity,
                save_dir=str(output),
                offline=config.tracking == "offline",
                log_model=False,
            )
        )
    checkpoint = ModelCheckpoint(dirpath=output / "checkpoints", monitor="val/loss", filename="best")
    trainer = lightning.Trainer(
        default_root_dir=output,
        max_epochs=config.epochs,
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "32-true",
        deterministic=True,
        enable_progress_bar=False,
        logger=loggers,
        callbacks=[checkpoint, EarlyStopping(monitor="val/loss", patience=config.patience, verbose=True)],
    )
    trainer.fit(PoseClassifier(config), loaders["train"], loaders["val"])
    print(f"Best checkpoint: {checkpoint.best_model_path}")


if __name__ == "__main__":
    main()
