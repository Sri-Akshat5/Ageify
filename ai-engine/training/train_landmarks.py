import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import yaml

from evaluation.metrics import landmark_nme
from facial_landmarks.model import CustomLandmarkCNN
from training.dataset_validator import identity_based_split, load_dataset_registry, validate_dataset_license
from training.onnx_export import export_to_onnx_and_register
from training.trainer_base import set_seed, train_model


class LandmarkCSVDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, input_size: int = 224):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.input_size = input_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_name = str(row.iloc[0])
        img_path = self.img_dir / img_name
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Missing image: {img_path}")
        orig_h, orig_w = img.shape[:2]
        img_rgb = cv2.cvtColor(cv2.resize(img, (self.input_size, self.input_size)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0

        coords = row.iloc[1:].to_numpy(dtype=np.float32).reshape(68, 2)
        coords[:, 0] /= max(orig_w, 1)
        coords[:, 1] /= max(orig_h, 1)
        vis = np.ones((68, 1), dtype=np.float32)
        target = np.concatenate([coords, vis], axis=1)  # (68, 3)
        return tensor, torch.from_numpy(target)


def landmark_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    coord_loss = nn.functional.smooth_l1_loss(preds[:, :, :2], targets[:, :, :2])
    vis_loss = nn.functional.binary_cross_entropy_with_logits(preds[:, :, 2], targets[:, :, 2])
    return coord_loss + 0.1 * vis_loss


def main(config_path: Path) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    registry = load_dataset_registry(Path("datasets/registry.yaml"))
    ds_entry = validate_dataset_license(
        registry, cfg["dataset"], require_commercial=cfg.get("require_commercial_license", False)
    )

    raw_dir = Path(ds_entry["raw_path"])
    train_df = pd.read_csv(raw_dir / "training.csv")
    test_df = pd.read_csv(raw_dir / "test.csv")

    identities = [str(x).rsplit("_", 1)[0] for x in train_df.iloc[:, 0]]
    tr_idx, val_idx, _ = identity_based_split(
        list(train_df.iloc[:, 0]), identities, val_ratio=0.15, test_ratio=0.05, seed=cfg.get("seed", 42)
    )

    input_size = cfg.get("input_size", 224)
    train_ds = LandmarkCSVDataset(train_df.iloc[tr_idx], raw_dir / "training", input_size)
    val_ds = LandmarkCSVDataset(train_df.iloc[val_idx], raw_dir / "training", input_size)
    test_ds = LandmarkCSVDataset(test_df, raw_dir / "test", input_size)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    device_pref = cfg.get("device", "auto")
    device = torch.device("cuda" if (device_pref == "auto" and torch.cuda.is_available()) else "cpu")

    model = CustomLandmarkCNN(num_landmarks=cfg.get("num_landmarks", 68))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=landmark_loss,
        optimizer=optimizer,
        epochs=cfg["epochs"],
        patience=cfg["patience"],
        device=device,
        checkpoint_dir=Path(cfg["checkpoint_dir"]),
        model_name=cfg["model_name"],
    )

    ckpt = torch.load(result["best_checkpoint"], map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    all_preds, all_gts = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            preds = model(inputs.to(device)).cpu().numpy()[:, :, :2]
            all_preds.append(preds)
            all_gts.append(targets.numpy()[:, :, :2])

    pred_arr = np.concatenate(all_preds, axis=0)
    gt_arr = np.concatenate(all_gts, axis=0)
    inter_ocular = np.linalg.norm(gt_arr[:, 36] - gt_arr[:, 45], axis=-1)
    eval_metrics = landmark_nme(pred_arr, gt_arr, inter_ocular)
    print("Test Landmark Metrics:", eval_metrics)

    export_to_onnx_and_register(
        model=model.cpu(),
        checkpoint_path=Path(result["best_checkpoint"]),
        onnx_output_path=Path(cfg["onnx_path"]),
        input_shape=(1, 3, input_size, input_size),
        model_name=cfg["model_name"],
        model_type="FACIAL_LANDMARKS",
        model_version=cfg["model_version"],
        architecture="CustomLandmarkCNN",
        dataset_versions={cfg["dataset"]: ds_entry["version"]},
        dataset_licenses={cfg["dataset"]: ds_entry["license_name"]},
        metrics=eval_metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/facial_landmarks.yaml"))
    args = parser.parse_args()
    main(args.config)

