"""Classification training loop for ResNet / EfficientNet."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    ReduceLROnPlateau,
    SequentialLR,
    StepLR,
)
from tqdm import tqdm

from models.architectures.efficientnet import EfficientNetModel
from models.architectures.resnet import ResNetModel
from models.data.dataloaders import build_dataloaders
from models.training.config import ClassifyTrainConfig


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and Torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device: str) -> torch.device:
    """Resolve ``auto`` / ``cpu`` / ``cuda`` device strings."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_classifier(
    config: ClassifyTrainConfig, num_classes: int, device: torch.device
):
    """Construct a ResNet or EfficientNet from config."""
    common = {
        "variant": config.model.variant,
        "num_classes": num_classes,
        "pretrained": config.model.pretrained,
        "weights_path": config.model.weights_path,
        "device": device,
        "freeze_backbone": config.model.freeze.backbone,
        "freeze_except_last_n": config.model.freeze.except_last_n,
    }
    arch = config.model.architecture
    if arch == "resnet":
        model = ResNetModel(**common)
    elif arch == "efficientnet":
        model = EfficientNetModel(**common)
    else:
        raise ValueError(f"Not a classifier architecture: {arch}")

    if config.model.freeze.unfreeze_modules:
        model.unfreeze_modules(config.model.freeze.unfreeze_modules)
    return model


def build_optimizer(model: nn.Module, config: ClassifyTrainConfig):
    """Create optimizer over trainable parameters only."""
    params = list(model.trainable_parameters())
    if not params:
        raise RuntimeError("No trainable parameters — check freeze settings")
    opt = config.train.optimizer
    if opt.name == "adamw":
        return AdamW(params, lr=opt.lr, weight_decay=opt.weight_decay)
    if opt.name == "sgd":
        return SGD(
            params,
            lr=opt.lr,
            momentum=opt.momentum,
            weight_decay=opt.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {opt.name}")


def build_scheduler(optimizer, config: ClassifyTrainConfig):
    """Create LR scheduler or ``None`` from config."""
    sched = config.train.scheduler
    if sched.name in {"none", "null", ""}:
        return None

    if sched.name == "step":
        return StepLR(optimizer, step_size=sched.step_size, gamma=sched.gamma)

    if sched.name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=sched.mode,
            factor=sched.factor,
            patience=sched.patience,
            min_lr=sched.eta_min,
        )

    if sched.name == "cosine":
        cosine_epochs = max(config.train.epochs - sched.warmup_epochs, 1)
        cosine = CosineAnnealingLR(
            optimizer, T_max=cosine_epochs, eta_min=sched.eta_min
        )
        if sched.warmup_epochs <= 0:
            return cosine
        warmup = LinearLR(
            optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=sched.warmup_epochs,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[sched.warmup_epochs],
        )

    raise ValueError(f"Unsupported scheduler: {sched.name}")


def _amp_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.float16


def step_scheduler(
    scheduler, metrics: dict[str, float], config: ClassifyTrainConfig
) -> None:
    """Step epoch-level schedulers, including plateau monitors."""
    if scheduler is None:
        return
    if isinstance(scheduler, ReduceLROnPlateau):
        monitor = config.train.scheduler.monitor
        if monitor not in metrics:
            raise KeyError(
                f"scheduler.monitor '{monitor}' not in metrics {list(metrics)}"
            )
        scheduler.step(metrics[monitor])
        return
    scheduler.step()


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


@torch.no_grad()
def evaluate(
    model: nn.Module, loader, device: torch.device, criterion
) -> dict[str, float]:
    """Run validation and return loss/accuracy."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        bs = images.size(0)
        total_loss += loss.item() * bs
        total_acc += _accuracy(logits, targets) * bs
        n += bs
    return {"val_loss": total_loss / max(n, 1), "val_accuracy": total_acc / max(n, 1)}


def train_classifier(config: ClassifyTrainConfig) -> dict:
    """Train a classification model from ``ClassifyTrainConfig``.

    Args:
        config: Parsed classification training config.

    Returns:
        Summary dict with best metrics and artifact paths.
    """
    set_seed(config.experiment.seed, config.experiment.deterministic)
    device = resolve_device(config.experiment.device)
    output_dir = Path(config.experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.source_path is not None:
        shutil.copy2(config.source_path, output_dir / "config.yml")

    assert config.data.train_dataset is not None
    assert config.data.val_dataset is not None

    loaders = build_dataloaders(
        train_spec={
            "name": config.data.train_dataset.name,
            "root": config.data.train_dataset.root,
            "split": config.data.train_dataset.split,
        },
        val_spec={
            "name": config.data.val_dataset.name,
            "root": config.data.val_dataset.root,
            "split": config.data.val_dataset.split,
        },
        batch_size=config.train.batch_size,
        num_workers=config.data.num_workers,
        image_size=config.data.image_size,
        transforms_recipe=config.data.transforms.recipe,
    )
    if loaders.transforms is not None:
        shutil.copy2(
            loaders.transforms.recipe_path,
            output_dir / "transforms_recipe.yml",
        )

    num_classes = config.model.num_classes or loaders.num_classes
    model = build_classifier(config, num_classes=num_classes, device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    mp = config.train.mixed_precision
    use_amp = bool(mp.enabled and device.type == "cuda")
    amp_dtype = _amp_dtype(mp.dtype)
    # GradScaler is for float16 AMP only; bfloat16 does not need it.
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    clip_cfg = config.train.grad_clip

    history: list[dict] = []
    early = config.train.early_stopping
    monitor_mode = early.mode if early else "max"
    best_metric = float("inf") if monitor_mode == "min" else float("-inf")
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    patience_left = early.patience if early else None

    print(
        f"Device: {device} | classes: {num_classes} | "
        f"amp={use_amp} dtype={mp.dtype} | "
        f"grad_clip={clip_cfg.enabled} max_norm={clip_cfg.max_norm} | "
        f"scheduler={config.train.scheduler.name}"
    )
    print(f"Train batches: {len(loaders.train)} | Val batches: {len(loaders.val)}")

    for epoch in range(1, config.train.epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        seen = 0

        pbar = tqdm(loaders.train, desc=f"epoch {epoch}/{config.train.epochs}")
        for step, (images, targets) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, targets)

            if use_scaler:
                scaler.scale(loss).backward()
                if clip_cfg.enabled:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), clip_cfg.max_norm
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if clip_cfg.enabled:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), clip_cfg.max_norm
                    )
                optimizer.step()

            bs = images.size(0)
            running_loss += loss.item() * bs
            running_acc += _accuracy(logits.detach(), targets) * bs
            seen += bs

            if step % config.logging.log_every_n_steps == 0:
                pbar.set_postfix(
                    loss=running_loss / seen,
                    acc=running_acc / seen,
                )

        train_loss = running_loss / max(seen, 1)
        train_acc = running_acc / max(seen, 1)
        val_metrics = evaluate(model, loaders.val, device, criterion)
        step_scheduler(
            scheduler,
            {
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                **val_metrics,
            },
            config,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            **val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"epoch {epoch}: "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_metrics['val_loss']:.4f} "
            f"val_acc={val_metrics['val_accuracy']:.4f}"
        )

        model.save(
            str(last_path),
            epoch=epoch,
            metrics=row,
            experiment=config.experiment.name,
        )

        monitor = early.monitor if early else "val_accuracy"
        current = row[monitor]
        improved = (
            current < best_metric if monitor_mode == "min" else current > best_metric
        )
        if improved:
            best_metric = current
            model.save(
                str(best_path),
                epoch=epoch,
                metrics=row,
                experiment=config.experiment.name,
                best=True,
            )
            if patience_left is not None and early is not None:
                patience_left = early.patience
        elif patience_left is not None:
            patience_left -= 1
            if patience_left <= 0:
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(best {monitor}={best_metric:.4f})"
                )
                break

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(history, indent=2))

    return {
        "output_dir": str(output_dir),
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_metric": best_metric,
        "history": history,
    }
