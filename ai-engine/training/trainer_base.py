import json
import random
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_weights_kaiming(module: torch.nn.Module) -> None:
    """Explicitly initialize all Conv/Linear layers from scratch (never load pretrained weights)."""
    if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
        torch.nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, torch.nn.BatchNorm2d):
        torch.nn.init.ones_(module.weight)
        torch.nn.init.zeros_(module.bias)


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: Callable,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    patience: int,
    device: torch.device,
    checkpoint_dir: Path,
    model_name: str,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
) -> Dict[str, object]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.apply(init_weights_kaiming)
    model.to(device)

    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = []
    best_ckpt = checkpoint_dir / f"{model_name}_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        for batch in train_loader:
            inputs, targets = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad()
            preds = model(inputs)
            loss = loss_fn(preds, targets)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_batches += 1

        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                inputs, targets = batch[0].to(device), batch[1].to(device)
                preds = model(inputs)
                loss = loss_fn(preds, targets)
                val_loss_sum += float(loss.item())
                val_batches += 1

        avg_train = train_loss_sum / max(train_batches, 1)
        avg_val = val_loss_sum / max(val_batches, 1)
        if scheduler is not None:
            scheduler.step()

        history.append({"epoch": epoch, "train_loss": avg_train, "val_loss": avg_val})
        print(f"[{model_name}] Epoch {epoch}/{epochs} | train_loss={avg_train:.4f} | val_loss={avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            epochs_no_improve = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_loss": avg_val}, best_ckpt)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[{model_name}] Early stopping triggered at epoch {epoch}")
                break

    history_path = checkpoint_dir / f"{model_name}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return {
        "best_checkpoint": str(best_ckpt),
        "best_val_loss": best_val_loss,
        "history_path": str(history_path),
        "epochs_completed": len(history),
    }

