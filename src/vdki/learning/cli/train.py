"""Train a two-head pose classifier on robot-disjoint manifest splits."""

from pathlib import Path

import hydra
import lightning
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, Logger, WandbLogger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from vdki.dataset import PROJECT_ROOT
from vdki.learning.training.config import TrainingConfig
from vdki.learning.training.data import AugmentedImageDataset, compute_class_weights, load_samples, read_splits
from vdki.learning.training.link_data import AugmentedLinkDataset
from vdki.learning.training.link_module import LinkPoseClassifier
from vdki.learning.training.mixed import add_blender
from vdki.learning.training.module import PoseClassifier


@hydra.main(version_base="1.3", config_path=str(PROJECT_ROOT / "configs" / "training"), config_name="training")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(TrainingConfig), cfg))
    if not isinstance(config, TrainingConfig) or config.tracking not in {"offline", "online", "disabled"}:
        raise ValueError("Expected training config with tracking=offline, online or disabled")
    output = Path(HydraConfig.get().runtime.output_dir)
    lightning.seed_everything(config.seed, workers=True)
    torch.set_num_threads(4)
    splits = read_splits(
        config.dataset.run,
        extra_train_runs=config.dataset.extra_train_runs,
        manifest=config.dataset.manifest,
    )
    if config.dataset.mix_blender:
        add_blender(splits["train"], config.dataset)
    elbow_weights, wrist_weights = compute_class_weights(splits["train"]) if config.use_class_weights else (None, None)
    if elbow_weights is not None and wrist_weights is not None:
        print(f"Class weights: elbow={elbow_weights.tolist()} wrist={wrist_weights.tolist()}", flush=True)
    link_model = config.model.name == "dinov2_links"
    loaders = {}
    for split, samples in splits.items():
        print(f"Loading {len(samples)} {split} samples", flush=True)
        base = load_samples(samples, config)
        use_augment = split == "train" and config.dataset.augment and config.model.name != "keypoint_mlp"
        data_split: Dataset[tuple[torch.Tensor, ...]] = base
        if use_augment and link_model:
            data_split = AugmentedLinkDataset(base, config.dataset.size)
        elif use_augment:
            flip_keypoints = config.model.name == "dinov2_keypoints"
            data_split = AugmentedImageDataset(base, config.dataset.size, flip_extra=flip_keypoints)
        loaders[split] = DataLoader(data_split, batch_size=config.batch_size, shuffle=split == "train")
    csv = CSVLogger(str(output), name="csv", version="")
    loggers: list[Logger] = [csv]
    if config.tracking != "disabled":
        loggers.append(
            WandbLogger(
                project=config.project,
                group=config.experiment_name,
                name=f"{config.experiment_name}-{output.name}",
                entity=config.entity,
                save_dir=str(output),
                offline=config.tracking == "offline",
                log_model=False,
            )
        )
    checkpoint = ModelCheckpoint(
        dirpath=output / "checkpoints", monitor="val/loss", filename="best", save_weights_only=True
    )
    pose_checkpoint = ModelCheckpoint(
        dirpath=output / "checkpoints", monitor="val/pose_acc", mode="max", filename="best_pose", save_weights_only=True
    )
    trainer = lightning.Trainer(
        default_root_dir=output,
        max_epochs=config.epochs,
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "32-true",
        deterministic=True,
        enable_progress_bar=False,
        log_every_n_steps=10,
        accumulate_grad_batches=config.accumulate_grad_batches,
        logger=loggers,
        callbacks=[
            checkpoint,
            pose_checkpoint,
            EarlyStopping(monitor="val/loss", patience=config.patience, verbose=True),
        ],
    )
    module: lightning.LightningModule = (
        LinkPoseClassifier(config)
        if link_model
        else PoseClassifier(config, elbow_weights=elbow_weights, wrist_weights=wrist_weights)
    )
    trainer.fit(module, loaders["train"], loaders["val"])
    print(f"Best checkpoint: {checkpoint.best_model_path}")
    print(f"Best pose checkpoint: {pose_checkpoint.best_model_path}")


if __name__ == "__main__":
    main()
